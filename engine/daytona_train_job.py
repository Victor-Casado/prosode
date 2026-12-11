#!/usr/bin/env python3
"""Prosode 100% Daytona Ephemeral GPU Training Job (`daytona_train_job.py`).

Upgraded to the H200-proven **Cond D+ Anti-Copy 1-to-1 Faithful Voice Translator** recipe
(`recipe_version = "translator_1to1_d_plus_v1"`):
  1. Read job config from `--job-file`, `--job-json`, or `PROSODE_JOB_JSON` / env vars.
  2. Enforce Law 1: Pure Pre-RLHF base models ONLY (`Qwen/Qwen3.5-9B-Base` default,
     `google/gemma-4-E4B` optional; rejects `-it`, `-Instruct`, `-Chat`, `-rlhf`).
  3. POST HMAC-SHA256 signed webhook `cleaning` -> `https://prosode.dev/internal/jobs/:id/webhook`.
  4. Download user writing samples from Cloudflare R2 (`samples_r2_key`), signed URL
     (`samples_url`), or inline `samples`, and pass through Zero-Orphan Cleanroom (`cleanroom.py`)
     preserving inline factual URLs while stripping quotes, CTAs, and orphan media refs.
  5. Load Pre-2022 human foundation (200 clean passages from `cc_news` + `c4`, cached in R2 at
     `cache/pre2022_foundation_v2.jsonl` storing `{id, text, words, ai_div, tele}` so repeat
     cold trains stay ~3 min) + synthesize Cond D+ Anti-Copy dual views via batched `Qwen/Qwen3-4B`
     (`batch_size=96`): View 1 `ai_divergent` + View 2 `telegraphic_lossless`.
  6. POST signed webhook `training` -> run Pure-Base LoRA SFT on the proven 65% `ai_divergent`
     (`build_translate_prompt`) + 35% `telegraphic_lossless` (`build_telegraphic_prompt`) mix
     (`r=16, alpha=32`, bf16, `lr=1.5e-4`, 2 epochs, `max_seq_len=1152`, `gradient_checkpointing=True`).
  7. Package (`adapter_config.json`, `adapter_model.safetensors`, `prosode_meta.json` with
     `"recipe_version": "translator_1to1_d_plus_v1"`) as `adapter.tar.gz` and upload to Cloudflare R2.
  8. POST signed webhook `ready` (or `failed` on exception) with metrics + `sandbox_id`.
  9. Exit cleanly so Daytona's `autoDeleteInterval` / `ttlMinutes` reaps this sandbox
     (or optional self-delete of strictly THIS `DAYTONA_SANDBOX_ID` only).

Multi-Agent Safety Rule:
  - NEVER lists or deletes any other sandbox. Only ever references its own `DAYTONA_SANDBOX_ID`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import hmac
import io
import json
import math
import os
import random
import shutil
import sys
import tarfile
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    try:  # On Windows, pyarrow (used by datasets) segfaults if its DLLs load after torch's
        import pyarrow  # noqa: F401
    except ImportError:
        pass

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cleanroom import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    HUMAN_FAITHFUL_V3_RECIPE,
    SYS_CHOPPY_LOSSLESS_NOTES,
    TRANSLATOR_RECIPE_VERSION,
    VOICE_PRE2022,
    build_prompt,
    clean_corpus,
    ensure_anchors_in_notes,
    is_clean_pre2022_passage,
    validate_pure_base_model,
)

NOTE_EXTRACTOR_MODEL = os.environ.get("PROSODE_NOTE_MODEL", "Qwen/Qwen3-4B")
DEFAULT_R2_BUCKET = "prosode-adapters"
DEFAULT_PRE2022_R2_KEY = "cache/pre2022_foundation_v3.jsonl"
DEFAULT_LOCAL_CACHE = Path(os.environ.get("PROSODE_CACHE_DIR", "/tmp/prosode_cache"))
DEFAULT_DAYTONA_API_URL = "https://app.daytona.io/api"
DEFAULT_MAX_SEQ_LEN = 832
# 8 GB GPUs: 4-bit models, small extraction batches, one training sample at a time
LOW_VRAM = os.environ.get("PROSODE_LOW_VRAM", "").strip().lower() in ("1", "true", "yes")


# ==============================================================================
# 1. DEC 2026 HF RUNTIME SHIMS & PURE-BASE MODEL LOADER
# ==============================================================================

def apply_runtime_shims() -> None:
    """Apply container-safe HF shims (httpx2/brotli & disable Triton JIT kernelize without gcc)."""
    try:
        import brotli
        import httpx2._decoders as _h2d

        try:
            brotli.Decompressor().process(b"", output_buffer_limit=1)
        except TypeError:
            _orig_init = _h2d.BrotliDecoder.__init__

            def _compat_init(self: Any) -> None:
                _orig_init(self)
                _orig_fn = self._decompress
                self._decompress = lambda data, output_buffer_limit=None, _f=_orig_fn: _f(data)

            _h2d.BrotliDecoder.__init__ = _compat_init  # type: ignore[method-assign]
    except Exception:
        pass

    try:
        import transformers.integrations.hub_kernels as _hk

        _hk.kernelize = lambda model, *a, **kw: model  # type: ignore[assignment]
    except Exception:
        pass
    try:
        import transformers.modeling_utils as _mu

        _mu.PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None  # type: ignore[method-assign]
    except Exception:
        pass


def load_pure_base_lm(model_id: str, device_map: str = "auto") -> tuple[Any, bool]:
    """Load a pure pre-RLHF base model in bf16 (handles CausalLM & Gemma-4 multimodal archs)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    apply_runtime_shims()
    validate_pure_base_model(model_id)
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    archs = getattr(cfg, "architectures", None) or []
    is_mm = any("ConditionalGeneration" in a or "ImageTextToText" in a for a in archs)
    cls = AutoModelForImageTextToText if is_mm else AutoModelForCausalLM
    model = cls.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
    )
    return model, is_mm


def _low_vram_4bit_config(quantize_lm_head: bool) -> Any:
    import torch
    from transformers import BitsAndBytesConfig

    kwargs: dict[str, Any] = {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch.bfloat16,
        "bnb_4bit_use_double_quant": True,
    }
    if quantize_lm_head:
        # Replacing bitsandbytes' default skip list is what lets lm_head go 4-bit too
        kwargs["llm_int8_skip_modules"] = ["visual", "vision", "merger"]
    return BitsAndBytesConfig(**kwargs)


def load_pure_base_lm_low_vram(model_id: str) -> tuple[Any, Any]:
    """Load the text model in 4-bit and move its input vocabulary table to CPU RAM.

    Returns (model, cpu_embedding_table). Callers look tokens up in the table and pass inputs_embeds.
    Peaks at about 7.2 GB on the GPU for 832-token samples with Qwen3.5-9B-Base.
    """
    import torch
    from transformers import AutoModelForCausalLM

    apply_runtime_shims()
    validate_pure_base_model(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=_low_vram_4bit_config(quantize_lm_head=True),
        trust_remote_code=True,
    )
    emb = model.get_input_embeddings()
    cpu_embed = emb.weight.detach().to("cpu")
    emb.weight = torch.nn.Parameter(torch.empty(0, device=emb.weight.device), requires_grad=False)
    # Quantizing while loading leaves ~2 GB of the card fragmented; a round trip through RAM packs it back
    model.to("cpu")
    _free_gpu()
    model.to("cuda")
    return model, cpu_embed


def match_multimodal_adapter_keys(adapter_dir: Path, model_id: str) -> None:
    """Rename a text-only adapter's keys to the layout the multimodal class uses (model.language_model.layers.*).

    The low-VRAM path trains on the text-only class, but the other backends load the multimodal one,
    and PEFT silently skips keys that don't match.
    """
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig

    archs = getattr(AutoConfig.from_pretrained(model_id, trust_remote_code=True), "architectures", None) or []
    if not any("ConditionalGeneration" in a or "ImageTextToText" in a for a in archs):
        return
    path = adapter_dir / "adapter_model.safetensors"
    old, new = "base_model.model.model.layers.", "base_model.model.model.language_model.layers."
    tensors = {(new + k[len(old):] if k.startswith(old) else k): v for k, v in load_file(str(path)).items()}
    save_file(tensors, str(path), metadata={"format": "pt"})


def _free_gpu() -> None:
    try:
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        gc.collect()


# ==============================================================================
# 2. CLOUDFLARE R2 (S3-COMPATIBLE) HELPERS & SAMPLE PARSING
# ==============================================================================

def get_r2_endpoint_url(account_id: str | None = None) -> str:
    acct = (account_id or os.environ.get("R2_ACCOUNT_ID", "")).strip()
    if not acct:
        raise RuntimeError("R2_ACCOUNT_ID is required for Cloudflare R2 S3 access.")
    return f"https://{acct}.r2.cloudflarestorage.com"


def has_r2_credentials() -> bool:
    return all(
        os.environ.get(k, "").strip()
        for k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
    )


def make_r2_client() -> tuple[Any, str]:
    """Create a boto3 S3 client pointed at Cloudflare R2 (`prosode-adapters`)."""
    import boto3
    from botocore.config import Config

    bucket = (os.environ.get("R2_BUCKET") or DEFAULT_R2_BUCKET).strip()
    access_key = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    if not (bucket and access_key and secret_key):
        raise RuntimeError(
            "Missing R2 credentials. Set R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, and R2_BUCKET."
        )
    client = boto3.client(
        "s3",
        endpoint_url=get_r2_endpoint_url(),
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}),
    )
    return client, bucket


def parse_samples_blob(raw_bytes: bytes) -> list[str | dict[str, Any]]:
    """Parse JSON list, `{samples: [...]}`, JSONL, or blank-line-separated plain text."""
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return []
    if text[0] in ("[", "{"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                if isinstance(parsed.get("samples"), list):
                    return parsed["samples"]
                if isinstance(parsed.get("items"), list):
                    return parsed["items"]
                if isinstance(parsed.get("text"), str):
                    return [parsed]
        except json.JSONDecodeError:
            pass
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and all(ln.startswith("{") and ln.endswith("}") for ln in lines[:5]):
        out: list[str | dict[str, Any]] = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                out.append(ln)
        return out
    if "\n---\n" in text:
        return [blk.strip() for blk in text.split("\n---\n") if blk.strip()]
    return [blk.strip() for blk in text.split("\n\n") if blk.strip()]


def fetch_user_samples(
    *,
    samples: list[str | dict[str, Any]] | None = None,
    samples_url: str | None = None,
    samples_r2_key: str | None = None,
    samples_file: str | None = None,
) -> list[str | dict[str, Any]]:
    """Load user writing samples from inline list, local file, signed URL, or R2 object key."""
    if samples:
        return list(samples)
    if samples_file:
        return parse_samples_blob(Path(samples_file).read_bytes())
    if samples_url:
        req = urllib.request.Request(samples_url, headers={"User-Agent": "prosode-daytona-train/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return parse_samples_blob(resp.read())
    if samples_r2_key:
        s3, bucket = make_r2_client()
        obj = s3.get_object(Bucket=bucket, Key=samples_r2_key.lstrip("/"))
        return parse_samples_blob(obj["Body"].read())
    raise ValueError("Provide one of 'samples', 'samples_file', 'samples_url', or 'samples_r2_key'.")


def package_adapter_to_r2(adapter_dir: Path, adapter_key: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Package LoRA safetensors + config + metadata and upload to Cloudflare R2."""
    (adapter_dir / "prosode_meta.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    s3, bucket = make_r2_client()
    key = adapter_key.lstrip("/")

    adapter_files = [
        p
        for p in sorted(adapter_dir.iterdir())
        if p.is_file() and p.name in ("adapter_config.json", "adapter_model.safetensors", "prosode_meta.json")
    ]
    if not adapter_files:
        raise RuntimeError(f"No LoRA adapter artifacts found in {adapter_dir}")

    if key.endswith(".zip"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in adapter_files:
                zf.write(p, arcname=p.name)
        payload = buf.getvalue()
        s3.put_object(Bucket=bucket, Key=key, Body=payload, ContentType="application/zip")
        return {"adapter_key": key, "bytes": len(payload), "format": "zip", "bucket": bucket}

    if key.endswith(".tar.gz") or key.endswith(".tgz"):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for p in adapter_files:
                tf.add(p, arcname=p.name)
        payload = buf.getvalue()
        s3.put_object(Bucket=bucket, Key=key, Body=payload, ContentType="application/gzip")
        return {"adapter_key": key, "bytes": len(payload), "format": "tar.gz", "bucket": bucket}

    prefix = key.rstrip("/")
    total_bytes = 0
    for p in adapter_files:
        data = p.read_bytes()
        total_bytes += len(data)
        s3.put_object(Bucket=bucket, Key=f"{prefix}/{p.name}", Body=data)
    return {"adapter_key": prefix, "bytes": total_bytes, "format": "prefix", "bucket": bucket}


# ==============================================================================
# 3. HMAC-SHA256 SIGNED WEBHOOK CALLBACKS
# ==============================================================================

def sign_webhook_payload(raw_body: bytes, secret: str, timestamp: str) -> str:
    """Compute HMAC-SHA256 webhook signature (`sha256=<hex>`) over `{timestamp}.{raw_body}`."""
    signed_bytes = f"{timestamp}.".encode("utf-8") + raw_body
    digest = hmac.new(secret.encode("utf-8"), signed_bytes, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def send_webhook_status(
    callback_url: str | None,
    *,
    job_id: str,
    voice_id: str,
    status: str,
    sandbox_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> bool:
    """POST HMAC-SHA256 signed status (`cleaning` -> `training` -> `ready` | `failed`)."""
    if not callback_url:
        return False

    ts = str(int(time.time()))
    payload: dict[str, Any] = {
        "job_id": job_id,
        "voice_id": voice_id,
        "status": status,
        "provider": "daytona",
        "timestamp": int(ts),
    }
    if sandbox_id:
        payload["provider_job_id"] = sandbox_id
        payload["sandbox_id"] = sandbox_id
    if extra:
        payload.update(extra)

    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "prosode-daytona-train/1.0",
        "X-Prosode-Timestamp": ts,
    }
    internal_secret = os.environ.get("PROSODE_INTERNAL_SECRET", "").strip()
    webhook_secret = (os.environ.get("PROSODE_WEBHOOK_SECRET", "") or internal_secret).strip()
    if webhook_secret:
        headers["X-Prosode-Signature"] = sign_webhook_payload(raw, webhook_secret, ts)
    if internal_secret:
        headers["Authorization"] = f"Bearer {internal_secret}"

    for attempt in range(3):
        try:
            req = urllib.request.Request(callback_url, data=raw, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=20) as resp:
                if 200 <= resp.status < 300:
                    print(f"[daytona-webhook] status={status} HTTP {resp.status}", flush=True)
                    return True
                print(f"[daytona-webhook] status={status} attempt={attempt + 1} HTTP {resp.status}", flush=True)
        except Exception as exc:
            print(f"[daytona-webhook] status={status} attempt={attempt + 1} warning: {exc}", flush=True)
        time.sleep(1.5 * (attempt + 1))
    return False


# ==============================================================================
# 4. PRE-2022 HUMAN FOUNDATION (V2) + ANTI-COPY DUAL VIEW EXTRACTION (Qwen3-4B)
# ==============================================================================

def _quantize_max_new_tokens(words: int) -> int:
    if words > 140:
        return 340
    if words > 70:
        return 240
    return 140


def _run_qwen3_4b_batched(
    mdl: Any,
    tok: Any,
    device: str,
    jobs: list[tuple[str, str, int]],
    batch_size: int = 96,
    label: str = "AntiCopyViews",
) -> list[str]:
    """Quantized max_new_tokens + length-sorted batched greedy generation with Qwen/Qwen3-4B."""
    import torch

    if not jobs:
        return []
    t0 = time.time()
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for sys_p, usr_p, _ in jobs
    ]

    def _bucket(nt: int) -> int:
        if nt <= 140:
            return 140
        if nt <= 240:
            return 240
        return 340

    order = sorted(range(len(jobs)), key=lambda i: (_bucket(jobs[i][2]), len(prompts[i])))
    outputs = [""] * len(jobs)

    for start in range(0, len(order), batch_size):
        chunk_idx = order[start : start + batch_size]
        max_nt = max(jobs[k][2] for k in chunk_idx)
        cp = [prompts[k] for k in chunk_idx]
        enc = tok(cp, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = mdl.generate(
                **enc,
                max_new_tokens=max_nt,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for j, orig_idx in enumerate(chunk_idx):
            outputs[orig_idx] = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
        del enc, gen

    print(f"[{label}] Generated {len(jobs)} views in {time.time() - t0:.1f}s (batch_size={batch_size})", flush=True)
    return outputs


def extract_choppy_lossless_notes_gpu(
    texts: list[str],
    batch_size: int = 96,
    label: str = "ChoppyLosslessNotes",
) -> list[str]:
    """Extract v3 choppy 4-9 word lossless shorthand notes via batched Qwen/Qwen3-4B + anchor safety net.

    Zero AI-prose rewriting enters training; 100% of URLs, @handles, $, %, numbers, and entities are preserved.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not texts:
        return []

    apply_runtime_shims()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(NOTE_EXTRACTOR_MODEL, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "auto", "trust_remote_code": True}
    if LOW_VRAM:
        load_kwargs.update(device_map={"": 0}, quantization_config=_low_vram_4bit_config(quantize_lm_head=False))
        batch_size = min(batch_size, 16)
    mdl = AutoModelForCausalLM.from_pretrained(NOTE_EXTRACTOR_MODEL, **load_kwargs).eval()

    jobs: list[tuple[str, str, int]] = []
    for t in texts:
        clipped = (t or "")[:1800]
        jobs.append((SYS_CHOPPY_LOSSLESS_NOTES, f"Extract choppy lossless fact bullets:\n\n{clipped}", 165))

    raw_outputs = _run_qwen3_4b_batched(mdl, tok, device, jobs, batch_size=batch_size, label=label)
    notes = [ensure_anchors_in_notes(orig_txt, raw) for orig_txt, raw in zip(texts, raw_outputs)]

    del mdl, tok
    _free_gpu()
    return notes


def load_or_build_pre2022_foundation(n_cc: int = 240, n_c4: int = 160) -> list[dict[str, Any]]:
    """Load cached 400 Pre-2022 passages + choppy lossless notes `{text, notes}` from local/R2 cache."""
    local_cache = DEFAULT_LOCAL_CACHE / "pre2022_foundation_v3.jsonl"
    min_required = max(10, (n_cc + n_c4) // 2)

    def _valid_v3_rows(rows: list[dict[str, Any]]) -> bool:
        return len(rows) >= min_required and all(
            isinstance(r, dict) and r.get("text") and r.get("notes")
            for r in rows
        )

    if local_cache.is_file():
        rows = [
            json.loads(ln)
            for ln in local_cache.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if _valid_v3_rows(rows):
            print(f"[Pre-2022 v3] Loaded {len(rows)} cached passages from {local_cache}", flush=True)
            return rows

    if has_r2_credentials():
        try:
            s3, bucket = make_r2_client()
            obj = s3.get_object(Bucket=bucket, Key=DEFAULT_PRE2022_R2_KEY)
            raw_text = obj["Body"].read().decode("utf-8", errors="replace")
            rows = [json.loads(ln) for ln in raw_text.splitlines() if ln.strip()]
            if _valid_v3_rows(rows):
                local_cache.parent.mkdir(parents=True, exist_ok=True)
                local_cache.write_text(raw_text, encoding="utf-8")
                print(f"[Pre-2022 v3] Loaded {len(rows)} cached passages from R2:{DEFAULT_PRE2022_R2_KEY}", flush=True)
                return rows
        except Exception:
            pass

    from datasets import load_dataset

    t0 = time.time()
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ds_name, cfg, lim, tag in [
        ("vblagoje/cc_news", None, n_cc, "cc_news"),
        ("allenai/c4", "en", n_c4, "c4"),
    ]:
        ds = (
            load_dataset(ds_name, cfg, split="train", streaming=True)
            if cfg
            else load_dataset(ds_name, split="train", streaming=True)
        )
        got = 0
        for idx, row in enumerate(ds):
            if idx > 30000 or got >= lim:
                break
            ok, cl = is_clean_pre2022_passage(row.get("text") or "")
            if not ok:
                continue
            key = cl[:80].lower()
            if key in seen:
                continue
            seen.add(key)
            out.append({"id": f"pre2022_{tag}_{got:04d}", "text": cl, "words": len(cl.split())})
            got += 1
        print(f"[Pre-2022 v3 {tag}] Collected {got} passages ({time.time() - t0:.1f}s)", flush=True)

    extracted = extract_choppy_lossless_notes_gpu([r["text"] for r in out], batch_size=96, label="Pre2022-ChoppyNotes")
    for r, n in zip(out, extracted):
        r["notes"] = n

    jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n"
    local_cache.parent.mkdir(parents=True, exist_ok=True)
    local_cache.write_text(jsonl, encoding="utf-8")

    if has_r2_credentials():
        try:
            s3, bucket = make_r2_client()
            s3.put_object(
                Bucket=bucket,
                Key=DEFAULT_PRE2022_R2_KEY,
                Body=jsonl.encode("utf-8"),
                ContentType="application/x-ndjson",
            )
            print(f"[Pre-2022 v3] Cached {len(out)} passages + choppy notes -> R2:{DEFAULT_PRE2022_R2_KEY}", flush=True)
        except Exception as exc:
            print(f"[Pre-2022 v3] R2 cache write warning: {exc}", flush=True)

    return out


# ==============================================================================
# 5. SAFE SELF-DELETE (STRICTLY THIS SANDBOX ID ONLY)
# ==============================================================================

def request_self_delete(sandbox_id: str | None) -> bool:
    """Optionally delete strictly THIS ephemeral training sandbox via Daytona REST API.

    NEVER lists sandboxes and NEVER touches any sandbox ID other than `sandbox_id`.
    """
    sid = (sandbox_id or "").strip()
    api_key = os.environ.get("DAYTONA_API_KEY", "").strip()
    if not (sid and api_key):
        return False
    base_url = (os.environ.get("DAYTONA_API_URL") or DEFAULT_DAYTONA_API_URL).rstrip("/")
    url = f"{base_url}/sandbox/{sid}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    org_id = os.environ.get("DAYTONA_ORGANIZATION_ID", "").strip()
    if org_id:
        headers["X-Daytona-Organization-ID"] = org_id
    req = urllib.request.Request(url, headers=headers, method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            print(f"[daytona-self-delete] DELETE /sandbox/{sid} -> HTTP {resp.status}", flush=True)
            return 200 <= resp.status < 300
    except Exception as exc:
        print(f"[daytona-self-delete] warning (autoDeleteInterval will reap): {exc}", flush=True)
        return False


# ==============================================================================
# 6. MAIN PURE-BASE LORA TRAINING JOB
# ==============================================================================

def run_training_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute the complete Prosode Cond D+ 1-to-1 Pure-Base LoRA training pipeline inside Daytona."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    job_id = str(job.get("job_id") or f"job_{uuid.uuid4().hex[:12]}")
    voice_id = str(job.get("voice_id") or "custom_voice")
    voice_desc = str(
        job.get("voice_description")
        or f"Authentic personal writing voice for {voice_id} (direct, concrete, zero corporate polish)"
    )
    base_model = validate_pure_base_model(str(job.get("base_model") or DEFAULT_BASE_MODEL))
    callback_url = job.get("callback_url") or os.environ.get("PROSODE_CALLBACK_URL")
    target_adapter_key = str(job.get("adapter_key") or f"adapters/{voice_id}/{job_id}/adapter.tar.gz")
    fmt = str(job.get("format") or "post")
    lora_r = int(job.get("lora_r", 32))
    lora_alpha = int(job.get("lora_alpha", 64))
    epochs = int(job.get("epochs", 2))
    lr = float(job.get("learning_rate", 1.4e-4))
    max_seq_len = int(job.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
    seed = int(job.get("seed", 2026))
    n_cc = int(job.get("pre2022_cc", 240))
    n_c4 = int(job.get("pre2022_c4", 160))
    upload_r2 = bool(job.get("r2_upload", has_r2_credentials()))
    sandbox_id = str(job.get("sandbox_id") or os.environ.get("DAYTONA_SANDBOX_ID") or "")

    work_dir = Path(job.get("work_dir") or f"/tmp/prosode_train_{job_id}")
    adapter_dir = Path(job.get("output_dir") or (work_dir / "adapter"))

    try:
        # ---- Stage 1: Cleaning & Anti-Copy Dual-View Synthesis ----
        send_webhook_status(
            callback_url,
            job_id=job_id,
            voice_id=voice_id,
            status="cleaning",
            sandbox_id=sandbox_id or None,
            extra={
                "progress_pct": 15,
                "base_model": base_model,
                "adapter_key": target_adapter_key,
                "recipe_version": TRANSLATOR_RECIPE_VERSION,
            },
        )

        raw_samples = fetch_user_samples(
            samples=job.get("samples"),
            samples_url=job.get("samples_url"),
            samples_r2_key=job.get("samples_r2_key"),
            samples_file=job.get("samples_file"),
        )
        clean_report = clean_corpus(raw_samples)
        clean_samples = clean_report["samples"]
        if len(clean_samples) < 5:
            raise ValueError(
                f"Only {len(clean_samples)} clean self-contained samples survived Zero-Orphan Cleanroom "
                f"(raw={clean_report['raw_count']}, reasons={clean_report['reasons']}). "
                "Provide at least 5 clean writing samples without orphan media/quote/CTA fragments."
            )

        pre2022 = load_or_build_pre2022_foundation(n_cc=n_cc, n_c4=n_c4)
        user_notes = extract_choppy_lossless_notes_gpu(
            [s["text"] for s in clean_samples],
            batch_size=96,
            label=f"ChoppyNotes-{voice_id}",
        )

        # v3 Human-Faithful Recipe: 100% choppy lossless shorthand notes -> pure human prose (0% AI paraphrasing!)
        upsample = clean_report["upsample_factor"]
        sft_examples: list[dict[str, str]] = [
            {"prompt": build_prompt(r["notes"], VOICE_PRE2022, r["words"], fmt="editorial"), "target": r["text"]}
            for r in pre2022
        ]
        for s, notes in zip(clean_samples, user_notes):
            s_fmt = s.get("format") or fmt
            ex = {"prompt": build_prompt(notes, voice_desc, s["words"], fmt=s_fmt), "target": s["text"]}
            for _ in range(upsample):
                sft_examples.append(ex)

        prose_pct = 0.0
        print(
            f"[daytona-train] recipe={HUMAN_FAITHFUL_V3_RECIPE} voice={voice_id} base={base_model} "
            f"r={lora_r}/{lora_alpha} total_sft={len(sft_examples)} "
            f"(pre2022={len(pre2022)} + user={len(clean_samples)}x{upsample}, 100% choppy_lossless_notes)",
            flush=True,
        )

        # ---- Stage 2: Training ----
        send_webhook_status(
            callback_url,
            job_id=job_id,
            voice_id=voice_id,
            status="training",
            sandbox_id=sandbox_id or None,
            extra={
                "progress_pct": 45,
                "base_model": base_model,
                "recipe_version": TRANSLATOR_RECIPE_VERSION,
                "clean_samples": len(clean_samples),
                "raw_samples": clean_report["raw_count"],
                "upsample_factor": upsample,
                "total_sft_examples": len(sft_examples),
                "clean_reasons": clean_report["reasons"],
            },
        )

        t_train = time.time()
        random.seed(seed)
        torch.manual_seed(seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        eos_id = tok.eos_token_id

        encoded: list[tuple[list[int], list[int]]] = []
        for ex in sft_examples:
            p_ids = tok.encode(ex["prompt"], add_special_tokens=True)
            t_ids = tok.encode(ex["target"], add_special_tokens=False) + [eos_id]
            ids = (p_ids + t_ids)[:max_seq_len]
            pc = min(len(p_ids), len(ids))
            labels = [-100] * pc + ids[pc:]
            if any(x != -100 for x in labels):
                encoded.append((ids, labels))

        cpu_embed = None
        if LOW_VRAM:
            model, cpu_embed = load_pure_base_lm_low_vram(base_model)
            is_mm = False
        else:
            model, is_mm = load_pure_base_lm(base_model, device_map="auto")
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        lora_kwargs: dict[str, Any] = {
            "r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": 0.05,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        }
        if is_mm:
            lora_kwargs["exclude_modules"] = r".*(visual|vision|audio|multi_modal_projector|merger).*"

        model = get_peft_model(model, LoraConfig(**lora_kwargs))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        bsz, grad_accum = (1, 16) if LOW_VRAM else (8, 2)  # same 16 samples per optimizer step
        total_steps = max(math.ceil(len(encoded) / (bsz * grad_accum)) * epochs, 1)
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)

        model.train()
        gstep = 0
        final_loss = 0.0
        for ep in range(epochs):
            # Length-grouped batching minimizes padding waste at max_seq_len=1152
            ordered = sorted(encoded, key=lambda x: len(x[0]) + random.randint(-28, 28))
            batches = [ordered[i : i + bsz] for i in range(0, len(ordered), bsz)]
            random.shuffle(batches)
            running_loss, nb = 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            for bi, batch in enumerate(batches):
                max_len = max(len(x[0]) for x in batch)
                inp = torch.full((len(batch), max_len), tok.pad_token_id, dtype=torch.long, device=device)
                att = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
                lbl = torch.full((len(batch), max_len), -100, dtype=torch.long, device=device)
                for j, (ids, lb) in enumerate(batch):
                    L = len(ids)
                    inp[j, :L] = torch.tensor(ids, dtype=torch.long)
                    att[j, :L] = 1
                    lbl[j, :L] = torch.tensor(lb, dtype=torch.long)
                if cpu_embed is not None:
                    embeds = cpu_embed[inp.cpu()].to(device).requires_grad_(True)
                    # Vocabulary logits only where there are labels (batch size is 1 here), not over the prompt
                    keep = (lbl[0, 1:] != -100).nonzero().squeeze(1)
                    out = model(inputs_embeds=embeds, attention_mask=att, logits_to_keep=keep)
                    loss = torch.nn.functional.cross_entropy(out.logits[0].float(), lbl[0, keep + 1])
                else:
                    out = model(input_ids=inp, attention_mask=att, labels=lbl)
                    loss = out.loss
                lv = float(loss.detach().cpu())
                (loss / grad_accum).backward()
                del out, loss, inp, att, lbl
                if cpu_embed is not None:
                    torch.cuda.empty_cache()  # hand cached blocks back so other apps on an 8 GB card keep their VRAM
                running_loss += lv
                nb += 1
                if (bi + 1) % grad_accum == 0 or (bi + 1) == len(batches):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    gstep += 1
                    final_loss = round(running_loss / max(nb, 1), 4)
                    if gstep % 25 == 0 or gstep == total_steps:
                        print(
                            f"[{voice_id} ep {ep + 1}/{epochs} step {gstep}/{total_steps}] "
                            f"loss={final_loss:.4f} ({time.time() - t_train:.1f}s)",
                            flush=True,
                        )

        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        if LOW_VRAM:
            match_multimodal_adapter_keys(adapter_dir, base_model)
        train_secs = round(time.time() - t_train, 1)

        del model, optimizer, scheduler, tok
        _free_gpu()

        # ---- Stage 3: Upload Adapter to Cloudflare R2 ----
        meta = {
            "recipe_version": TRANSLATOR_RECIPE_VERSION,
            "job_id": job_id,
            "voice_id": voice_id,
            "voice_description": voice_desc,
            "base_model": base_model,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "epochs": epochs,
            "max_seq_len": max_seq_len,
            "clean_samples": len(clean_samples),
            "pre2022_samples": len(pre2022),
            "upsample_factor": upsample,
            "mix_ai_div_pct": prose_pct,
            "mix_tele_pct": round(100.0 - prose_pct, 1),
            "final_loss": final_loss,
            "train_seconds": train_secs,
            "provider": "daytona",
            "sandbox_id": sandbox_id or None,
            "created_at": int(time.time()),
        }
        (adapter_dir / "prosode_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        upload_info = package_adapter_to_r2(adapter_dir, target_adapter_key, meta) if upload_r2 else None
        total_secs = round(time.time() - t_all, 1)

        result = {
            "ok": True,
            "status": "ready",
            "progress_pct": 100,
            "provider": "daytona",
            "recipe_version": TRANSLATOR_RECIPE_VERSION,
            "sandbox_id": sandbox_id or None,
            "job_id": job_id,
            "voice_id": voice_id,
            "base_model": base_model,
            "r2_adapter_key": upload_info["adapter_key"] if upload_info else target_adapter_key,
            "adapter_key": upload_info["adapter_key"] if upload_info else target_adapter_key,
            "adapter_bytes": upload_info["bytes"] if upload_info else 0,
            "clean_samples": len(clean_samples),
            "raw_samples": clean_report["raw_count"],
            "clean_reasons": clean_report["reasons"],
            "final_loss": final_loss,
            "train_seconds": train_secs,
            "total_seconds": total_secs,
            "local_adapter_dir": str(adapter_dir),
        }
        send_webhook_status(
            callback_url,
            job_id=job_id,
            voice_id=voice_id,
            status="ready",
            sandbox_id=sandbox_id or None,
            extra=result,
        )
        print(
            f"[daytona-train] READY recipe={TRANSLATOR_RECIPE_VERSION} voice={voice_id} "
            f"job={job_id} ({total_secs}s)",
            flush=True,
        )
        return result

    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[daytona-train] FAILED voice={voice_id} job={job_id}: {err_msg}", flush=True)
        send_webhook_status(
            callback_url,
            job_id=job_id,
            voice_id=voice_id,
            status="failed",
            sandbox_id=sandbox_id or None,
            extra={"error": err_msg, "error_message": err_msg, "base_model": base_model},
        )
        raise
    finally:
        if work_dir.exists() and not job.get("output_dir"):
            shutil.rmtree(work_dir, ignore_errors=True)


def load_job_from_env_or_args(args: argparse.Namespace) -> dict[str, Any]:
    """Merge job manifest from CLI file/JSON or Daytona sandbox environment variables."""
    job: dict[str, Any] = {}
    if os.environ.get("PROSODE_JOB_JSON", "").strip():
        job.update(json.loads(os.environ["PROSODE_JOB_JSON"]))
    if args.job_file:
        job.update(json.loads(Path(args.job_file).read_text(encoding="utf-8")))
    if args.job_json:
        job.update(json.loads(args.job_json))

    env_map = {
        "job_id": "PROSODE_JOB_ID",
        "voice_id": "PROSODE_VOICE_ID",
        "voice_description": "PROSODE_VOICE_DESCRIPTION",
        "samples_r2_key": "PROSODE_SAMPLES_R2_KEY",
        "samples_url": "PROSODE_SAMPLES_URL",
        "base_model": "PROSODE_BASE_MODEL",
        "adapter_key": "PROSODE_ADAPTER_KEY",
        "callback_url": "PROSODE_CALLBACK_URL",
        "format": "PROSODE_FORMAT",
        "sandbox_id": "DAYTONA_SANDBOX_ID",
    }
    for field, env_name in env_map.items():
        if not job.get(field) and os.environ.get(env_name, "").strip():
            job[field] = os.environ[env_name].strip()

    for int_field, env_name in (
        ("lora_r", "PROSODE_LORA_R"),
        ("lora_alpha", "PROSODE_LORA_ALPHA"),
        ("epochs", "PROSODE_EPOCHS"),
    ):
        if int_field not in job and os.environ.get(env_name, "").strip():
            job[int_field] = int(os.environ[env_name].strip())

    if "learning_rate" not in job and os.environ.get("PROSODE_LR", "").strip():
        job["learning_rate"] = float(os.environ["PROSODE_LR"].strip())

    return job


def main() -> None:
    ap = argparse.ArgumentParser(description="Prosode ephemeral Daytona GPU LoRA training job.")
    ap.add_argument("--job-file", type=str, default=None, help="Path to JSON job manifest.")
    ap.add_argument("--job-json", type=str, default=None, help="Inline JSON job manifest.")
    ap.add_argument(
        "--self-delete",
        action="store_true",
        default=os.environ.get("PROSODE_SELF_DELETE", "false").strip().lower() in ("1", "true", "yes"),
        help="Delete strictly this Daytona sandbox ID after completion.",
    )
    args = ap.parse_args()

    job = load_job_from_env_or_args(args)
    sandbox_id = str(job.get("sandbox_id") or os.environ.get("DAYTONA_SANDBOX_ID") or "")
    try:
        run_training_job(job)
    finally:
        if args.self_delete and sandbox_id:
            request_self_delete(sandbox_id)


if __name__ == "__main__":
    main()
