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
import re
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
    PROSODE_V2_RECIPE,
    SYS_CHOPPY_LOSSLESS_NOTES,
    TRANSLATOR_RECIPE_VERSION,
    VOICE_PRE2022,
    build_prompt,
    clean_corpus,
    effective_word_count,
    ensure_anchors_in_notes,
    is_cjk_heavy,
    is_clean_pre2022_passage,
    is_likely_non_english,
    shuffle_note_bullets,
    split_sentences,
    validate_pure_base_model,
)

NOTE_EXTRACTOR_MODEL = os.environ.get("PROSODE_NOTE_MODEL", "Qwen/Qwen3-4B")
DEFAULT_R2_BUCKET = "prosode-adapters"
DEFAULT_PRE2022_R2_KEY = "cache/pre2022_foundation_v3.jsonl"
DEFAULT_LOCAL_CACHE = Path(os.environ.get("PROSODE_CACHE_DIR", "/tmp/prosode_cache"))
DEFAULT_DAYTONA_API_URL = "https://app.daytona.io/api"
DEFAULT_MAX_SEQ_LEN = 1152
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
        clipped = (t or "")[:2400]
        wc = effective_word_count(clipped)
        non_en_or_cjk = is_cjk_heavy(clipped) or is_likely_non_english(clipped)
        if wc > 140:
            nt = 340 if non_en_or_cjk else 280
        elif wc > 75:
            nt = 260 if non_en_or_cjk else 220
        else:
            nt = 220 if is_cjk_heavy(clipped) else 175
        jobs.append((SYS_CHOPPY_LOSSLESS_NOTES, f"Extract choppy lossless fact bullets:\n\n{clipped}", nt))

    raw_outputs = _run_qwen3_4b_batched(mdl, tok, device, jobs, batch_size=batch_size, label=label)
    notes = [ensure_anchors_in_notes(orig_txt, raw) for orig_txt, raw in zip(texts, raw_outputs)]

    del mdl, tok
    _free_gpu()
    return notes


# ==============================================================================
# 4B. PROSODE V2 CLOUD VOICE PLAYBOOK DISTILLER & PURE-USER SFT SCHEDULE
# ==============================================================================

PLAYBOOK_VERSION = "v2"
VALID_PLAYBOOK_CHANNELS: tuple[str, ...] = (
    "x_post",
    "email_reply",
    "cold_email",
    "article",
    "announcement",
    "general",
)
VALID_RECOMMENDED_MODES: tuple[str, ...] = ("auto", "notes", "translate")
VALID_RECOMMENDED_PERSONS: dict[str, str] = {
    "auto": "auto",
    "i": "I",
    "we": "we",
    "none": "none",
}

MAX_PURPOSE_CHARS = 400
MAX_ANATOMY_BEATS = 8
MAX_BULLET_PREP_RULES = 12
MAX_SIGNATURE_MOVES = 10
MAX_TABOOS = 12
MAX_EXEMPLARS = 3
MAX_EXEMPLAR_EXCERPT_CHARS = 280
MAX_INTERVIEW_CONTEXT_CHARS = 2000
MAX_PLAYBOOK_MARKDOWN_CHARS = 12000

PLAYBOOK_CHANNEL_TEMPLATES: dict[str, dict[str, Any]] = {
    "x_post": {
        "purpose": "Short, sharp social posts and replies written for fast-scrolling readers.",
        "anatomy": [
            {"beat": "Hook", "goal": "Open with a concrete claim, observation, or sharp contrast.", "typical_length": "1 line"},
            {"beat": "Mechanism", "goal": "Back the claim with one specific fact, number, or real example.", "typical_length": "1-2 sentences"},
            {"beat": "Verdict", "goal": "Land the takeaway or question cleanly without a pitchy closer.", "typical_length": "1 line"},
        ],
        "bullet_prep_rules": [
            "Order notes from sharpest claim first to concrete proof second; drop background throat-clearing.",
            "Keep notes to 2-4 telegraphic factual fragments so the LoRA owns the punchy rhythm.",
            "Include exact numbers, tool names, or @handles verbatim; omit hashtags unless the user asked for them.",
        ],
        "signature_moves": [
            "Leads directly with the point instead of warm-up framing.",
            "Uses concrete numbers and named artifacts over abstract claims.",
        ],
        "taboos": [
            "Never open with generic validation ('Great point!', 'Love this!').",
            "Avoid corporate wrap-up cliches, emoji spam, and stacked hashtags.",
        ],
        "recommended_params": {
            "mode": "notes",
            "format": "x_post",
            "target_words_min": 15,
            "target_words_max": 65,
            "person": "I",
            "return_candidates": 2,
            "temperature": 0.85,
        },
    },
    "email_reply": {
        "purpose": "Direct email replies answering questions, confirming details, and moving threads forward.",
        "anatomy": [
            {"beat": "Greeting", "goal": "Short direct greeting matching the recipient's first name.", "typical_length": "2-3 words"},
            {"beat": "Direct Answer", "goal": "Answer the core question or state the status in the first sentence.", "typical_length": "1-2 sentences"},
            {"beat": "Next Step", "goal": "Give one concrete next step, link, or time option and sign off cleanly.", "typical_length": "1 sentence"},
        ],
        "bullet_prep_rules": [
            "Put recipient name, direct answer, and any exact dates/links/numbers in the first 2-3 bullets.",
            "Pass the incoming email thread in `context` rather than repeating it inside `notes`.",
            "Omit filler pleasantries ('Hope you are doing well', 'Thanks so much for reaching out').",
        ],
        "signature_moves": [
            "Answers the sender's main question immediately in line one.",
            "Closes cleanly with one clear next step instead of hedging.",
        ],
        "taboos": [
            "Never pad replies with 'I hope this email finds you well' or 'Please do not hesitate to reach out'.",
            "Avoid repeating facts already obvious from the quoted thread.",
        ],
        "recommended_params": {
            "mode": "notes",
            "format": "email",
            "target_words_min": 25,
            "target_words_max": 110,
            "person": "I",
            "return_candidates": 2,
            "temperature": 0.82,
        },
    },
    "cold_email": {
        "purpose": "Concise outbound emails that earn a reply through concrete relevance, not pitch fluff.",
        "anatomy": [
            {"beat": "Context Trigger", "goal": "Reference one specific detail about the recipient or their work.", "typical_length": "1 sentence"},
            {"beat": "Concrete Value", "goal": "State the single mechanism or proof point in plain terms.", "typical_length": "1-2 sentences"},
            {"beat": "Low-Friction Ask", "goal": "End with one simple yes/no question or link.", "typical_length": "1 sentence"},
        ],
        "bullet_prep_rules": [
            "Keep notes strictly to 3-4 bullets: recipient trigger, concrete offer/proof, and single low-friction question.",
            "Pass prospect/account background in `context` and exact URLs/metrics in `notes`.",
            "Avoid stuffing a full feature list into one email; focus on one sharp angle.",
        ],
        "signature_moves": [
            "Stays ultra-short and scannable on a phone screen.",
            "Uses specific observations over generic flattery.",
        ],
        "taboos": [
            "Never use SaaS pitch filler ('streamline workflows', 'unlock synergies', 'game-changer').",
            "Avoid multi-paragraph biographies or pushy calendar-link closers on first touch.",
        ],
        "recommended_params": {
            "mode": "notes",
            "format": "email",
            "target_words_min": 25,
            "target_words_max": 85,
            "person": "I",
            "return_candidates": 2,
            "temperature": 0.84,
        },
    },
    "article": {
        "purpose": "Long-form essays, newsletters, technical explainers, or editorial articles.",
        "anatomy": [
            {"beat": "Thesis / Lead", "goal": "Frame the core tension, finding, or argument up front.", "typical_length": "1 short paragraph"},
            {"beat": "Evidence & Mechanism", "goal": "Walk through concrete mechanics, data, or worked examples.", "typical_length": "2-4 paragraphs"},
            {"beat": "Tradeoff / Catch", "goal": "Name the non-obvious constraint, failure mode, or nuance.", "typical_length": "1-2 paragraphs"},
            {"beat": "Takeaway", "goal": "Close on the practical implication without a generic summary paragraph.", "typical_length": "1 short paragraph"},
        ],
        "bullet_prep_rules": [
            "Draft one section or tight argument block at a time (or ordered section bullets) rather than dumping an unstructured brain-dump.",
            "Include exact metrics, dates, code identifiers, and URLs in `notes` and unfamiliar terms in `glossary`.",
            "Skip summary cliches ('In conclusion', 'To wrap up'); end on the sharpest concrete point.",
        ],
        "signature_moves": [
            "Builds arguments from specific mechanics and numbers rather than hand-wavy trends.",
            "Names tradeoffs explicitly instead of writing one-sided hype.",
        ],
        "taboos": [
            "Never open with 'In today's fast-paced world' or close with 'In conclusion'.",
            "Avoid repetitive 'Not X, but Y' contrast cliches across consecutive paragraphs.",
        ],
        "recommended_params": {
            "mode": "notes",
            "format": "prose",
            "target_words_min": 140,
            "target_words_max": 450,
            "person": "auto",
            "return_candidates": 2,
            "temperature": 0.82,
        },
    },
    "announcement": {
        "purpose": "Product launches, changelogs, and customer updates communicating what shipped and why it matters.",
        "anatomy": [
            {"beat": "What Shipped", "goal": "Name the exact release, feature, or change in sentence one.", "typical_length": "1-2 sentences"},
            {"beat": "Before vs After", "goal": "State the measurable improvement or problem solved with real numbers.", "typical_length": "1-2 paragraphs"},
            {"beat": "How to Try It", "goal": "Provide exact availability, pricing/rollout details, and link.", "typical_length": "1-2 sentences"},
        ],
        "bullet_prep_rules": [
            "Lead `notes` with the concrete shipped artifact, version/date, and measured impact.",
            "Put exact product names, flags, endpoints, and URLs verbatim in `notes` (and `protected_spans` when critical).",
            "Cut self-congratulatory hype ('We are thrilled/excited to announce').",
        ],
        "signature_moves": [
            "Leads with the concrete change and measurable delta.",
            "Gives readers an immediate path to use or inspect what shipped.",
        ],
        "taboos": [
            "Never open with 'We are thrilled to announce' or vague marketing superlatives.",
            "Avoid hiding availability or concrete limits behind buzzwords.",
        ],
        "recommended_params": {
            "mode": "notes",
            "format": "announcement",
            "target_words_min": 60,
            "target_words_max": 220,
            "person": "we",
            "return_candidates": 2,
            "temperature": 0.82,
        },
    },
    "general": {
        "purpose": "Everyday writing rendered in the author's natural sentence rhythm and tone.",
        "anatomy": [
            {"beat": "Point First", "goal": "State the main update, claim, or answer up front.", "typical_length": "1-2 sentences"},
            {"beat": "Supporting Facts", "goal": "Lay out the concrete details, numbers, and context in logical order.", "typical_length": "1-2 paragraphs"},
            {"beat": "Clean Close", "goal": "End directly on the takeaway or next action.", "typical_length": "1 sentence"},
        ],
        "bullet_prep_rules": [
            "Order `notes` in the exact sequence the reader should encounter each fact.",
            "Keep bullets crisp and factual; let the voice LoRA supply transitions and sentence cadence.",
            "Preserve exact names, numbers, dates, and URLs verbatim.",
        ],
        "signature_moves": [
            "Gets to the point directly with natural sentence variation.",
        ],
        "taboos": [
            "Avoid generic AI transition filler ('Moreover', 'Furthermore', 'It is worth noting').",
            "Never invent facts, metrics, or links not supplied in `notes` or `context`.",
        ],
        "recommended_params": {
            "mode": "notes",
            "format": "auto",
            "target_words_min": 40,
            "target_words_max": 180,
            "person": "auto",
            "return_candidates": 2,
            "temperature": 0.84,
        },
    },
}

SYS_DISTILL_PLAYBOOK = (
    "You are an editorial voice analyst distilling a Cloud Voice Playbook from an author's real writing samples.\n"
    "Output ONLY one valid JSON object (no markdown fences, no commentary, no thinking).\n"
    "Schema:\n"
    "{\n"
    '  "version": "v2",\n'
    '  "channel": "x_post" | "email_reply" | "cold_email" | "article" | "announcement" | "general",\n'
    '  "purpose": "<1-2 crisp sentences describing what this voice writes and its register>",\n'
    '  "anatomy": [{"beat": "<short beat name>", "goal": "<what this beat accomplishes>", "typical_length": "<e.g. 1 sentence>"}],\n'
    '  "bullet_prep_rules": ["<concrete instruction for how an agent should order/shape raw notes for this author>"],\n'
    '  "signature_moves": ["<observed recurring rhetorical/structural habit in the samples>"],\n'
    '  "taboos": ["<specific phrasing, tone, or structural patterns this author avoids>"],\n'
    '  "exemplars": [{"sample_index": 1, "label": "<short label>", "beat_breakdown": "<Beat1 -> Beat2>"}],\n'
    '  "recommended_params": {"mode": "notes", "format": "<x_post|email|prose|announcement|auto>", "target_words_min": 30, "target_words_max": 140, "person": "I"|"we"|"none"|"auto", "return_candidates": 2, "temperature": 0.84}\n'
    "}\n"
    "RULES:\n"
    "- Base every beat, move, rule, and taboo strictly on concrete recurring patterns visible across multiple provided samples, interview context, and user voice_edits.\n"
    "- NEVER invent generic beats like 'Call to Action', 'CTA', or 'Conclusion' unless clearly recurring across at least 3 samples.\n"
    "- Order anatomy beats strictly in narrative sequence from opening -> middle/body -> closing (any closing/verdict/CTA beat MUST be last, never mid-list).\n"
    "- NEVER output generic textbook clichés ('Avoid passive voice', 'Use active voice', 'Be clear and concise', 'Keep sentences engaging') in rules, signature_moves, or taboos.\n"
    "- Keep 3-5 anatomy beats, 4-6 bullet_prep_rules, 3-5 signature_moves, 3-5 taboos, and 2-3 exemplars.\n"
    "- For exemplars, ALWAYS cite valid 1-based `sample_index` from the provided samples; do NOT invent quotes.\n"
    "- For each exemplar's `beat_breakdown`, list ONLY the beats actually present inside THAT specific excerpt (a 1-sentence question gets 1 beat, NEVER stamp a 4-beat template onto a 1-sentence sample).\n"
    "- Infer general structural preferences and taboos from `voice_edits`, NEVER promote a literal quoted phrase from a single `voice_edit` into `signature_moves`.\n"
    "- Be concrete and operational so an AI agent preparing bullet notes hits this author's structure on try one."
)


def _pb_clip(val: Any, max_len: int) -> str:
    s = str(val if val is not None else "").replace("\r\n", "\n").strip()
    if not s:
        return ""
    if len(s) > max_len:
        return f"{s[: max(1, max_len - 1)].rstrip()}…"
    return s


def _pb_one_line(val: Any, max_len: int) -> str:
    s = re.sub(r"\s+", " ", str(val if val is not None else "")).strip()
    if not s:
        return ""
    if len(s) > max_len:
        return f"{s[: max(1, max_len - 1)].rstrip()}…"
    return s


def _pb_dedupe_strings(items: Any, *, max_items: int = 12, max_chars: int = 240) -> list[str]:
    if not isinstance(items, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, (str, int, float)) or isinstance(item, bool):
            continue
        cleaned = _pb_one_line(item, max_chars)
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if len(out) >= max_items:
            break
    return out


def normalize_interview_context(raw: Any) -> str | dict[str, Any] | None:
    """Normalize optional interview_context matching `prosode-site/src/playbook.js`."""
    if raw is None:
        return None
    if isinstance(raw, str):
        trimmed = raw.replace("\r\n", "\n").strip()
        if not trimmed:
            return None
        if trimmed.startswith("{") and trimmed.endswith("}"):
            try:
                parsed = json.loads(trimmed)
                if isinstance(parsed, dict):
                    return normalize_interview_context(parsed)
            except Exception:
                pass
        return trimmed[:MAX_INTERVIEW_CONTEXT_CHARS]
    if isinstance(raw, dict):
        clean_obj: dict[str, Any] = {}
        keys = 0
        for k, v in raw.items():
            if keys >= 24:
                break
            key = _pb_one_line(k, 64)
            if not key or v is None:
                continue
            if isinstance(v, str):
                sv = v.replace("\r\n", "\n").strip()[:400]
                if sv:
                    clean_obj[key] = sv
                    keys += 1
            elif isinstance(v, bool) or (isinstance(v, (int, float)) and math.isfinite(float(v))):
                clean_obj[key] = v
                keys += 1
            elif isinstance(v, list):
                arr = _pb_dedupe_strings(v, max_items=10, max_chars=160)
                if arr:
                    clean_obj[key] = arr
                    keys += 1
        if not clean_obj:
            return None
        serialized = json.dumps(clean_obj, ensure_ascii=False)
        if len(serialized) <= MAX_INTERVIEW_CONTEXT_CHARS:
            return clean_obj
        return format_interview_context_text(clean_obj)[:MAX_INTERVIEW_CONTEXT_CHARS]
    return None


def format_interview_context_text(interview_context: Any) -> str:
    if not interview_context:
        return ""
    if isinstance(interview_context, str):
        return interview_context.strip()[:MAX_INTERVIEW_CONTEXT_CHARS]
    if isinstance(interview_context, dict):
        parts: list[str] = []
        for k, v in interview_context.items():
            if v is None:
                continue
            val_str = ", ".join(str(x) for x in v) if isinstance(v, list) else str(v)
            if val_str.strip():
                parts.append(f"{str(k).replace('_', ' ')}: {val_str.strip()}")
        return "; ".join(parts)[:MAX_INTERVIEW_CONTEXT_CHARS]
    return ""


def infer_playbook_channel(
    voice_id: str = "",
    voice_desc: str = "",
    context_type: str = "",
    explicit_channel: str | None = None,
) -> str:
    """Mirror `inferPlaybookChannel` in `prosode-site/src/playbook.js`."""
    raw_exp = str(explicit_channel or "").strip().lower()
    if raw_exp in VALID_PLAYBOOK_CHANNELS:
        return raw_exp

    ctx = str(context_type or "").strip().lower()
    hay = " ".join(p for p in (voice_id, voice_desc, ctx) if p).lower()

    if ctx == "email_reply" or re.search(r"\b(email_?reply|inbound|support_?repl|inbox_?repl|reply_?email)\b", hay):
        return "email_reply"
    if ctx == "cold_email" or re.search(r"\b(cold_?email|outbound|outreach|sales_?email|prospect)\b", hay):
        return "cold_email"
    if ctx == "x_post" or re.search(r"\b(x_post|twitter|tweet|indie_x|social|thread|linkedin_post)\b", hay):
        return "x_post"
    if ctx == "announcement" or re.search(r"\b(announcement|changelog|release|launch|ship_?note)\b", hay):
        return "announcement"
    if ctx == "article" or re.search(r"\b(article|essay|blog|substack|newsletter|docs?|reference|guide|memo)\b", hay):
        return "article"
    if re.search(r"\b(email|reply|replies)\b", hay):
        return "email_reply"
    return "general"


def _percentile_sorted(sorted_vals: list[int], frac: float) -> int:
    if not sorted_vals:
        return 0
    idx = int(round((len(sorted_vals) - 1) * max(0.0, min(1.0, frac))))
    return sorted_vals[max(0, min(len(sorted_vals) - 1, idx))]


_FP_SINGULAR_RE = re.compile(r"\b(?:I|I'm|I've|I'd|I'll|my|me|mine)\b")
_FP_PLURAL_RE = re.compile(r"\b(?:we|we're|we've|we'd|we'll|our|ours|us)\b", re.IGNORECASE)


def compute_corpus_stats(clean_samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute deterministic corpus word-length, language, pronoun, and paragraph stats."""
    texts = [str(s.get("text") or "").strip() for s in clean_samples if str(s.get("text") or "").strip()]
    if not texts:
        return {
            "n_samples": 0,
            "median_words": 80,
            "p20_words": 40,
            "p80_words": 140,
            "p85_words": 160,
            "is_non_english": False,
            "non_english_ratio": 0.0,
            "dominant_person": "auto",
            "avg_paragraphs": 1.0,
            "median_paragraphs": 1,
            "single_para_pct": 100.0,
            "multi_para_pct": 0.0,
            "target_words_min": 35,
            "target_words_max": 160,
            "return_candidates": 2,
        }

    wcs = sorted(effective_word_count(t) for t in texts)
    p20 = _percentile_sorted(wcs, 0.20)
    median_w = _percentile_sorted(wcs, 0.50)
    p80 = _percentile_sorted(wcs, 0.80)
    p85 = _percentile_sorted(wcs, 0.85)

    non_en_hits = sum(1 for t in texts if is_likely_non_english(t) or is_cjk_heavy(t))
    non_en_ratio = non_en_hits / max(len(texts), 1)
    is_non_en = non_en_ratio >= 0.35

    if is_non_en:
        dominant_person = "auto"
    else:
        i_hits = sum(1 for t in texts if _FP_SINGULAR_RE.search(t))
        we_hits = sum(1 for t in texts if _FP_PLURAL_RE.search(t))
        i_frac = i_hits / len(texts)
        we_frac = we_hits / len(texts)
        if i_frac >= 0.38 and i_frac >= we_frac * 1.2:
            dominant_person = "I"
        elif we_frac >= 0.32 and we_frac > i_frac * 1.1:
            dominant_person = "we"
        elif (i_frac + we_frac) < 0.14:
            dominant_person = "none"
        else:
            dominant_person = "auto"

    para_counts = sorted(max(1, len([p for p in re.split(r"\n\s*\n+", t) if p.strip()])) for t in texts)
    avg_paras = round(sum(para_counts) / len(para_counts), 2)
    med_paras = _percentile_sorted(para_counts, 0.50)
    single_pct = round(100.0 * sum(1 for c in para_counts if c == 1) / len(para_counts), 1)

    target_min = max(8, min(2000, int(round(p20 * 0.90))))
    target_max = max(target_min + 12, min(2500, int(round(p85 * 1.15))))

    return {
        "n_samples": len(texts),
        "median_words": median_w,
        "p20_words": p20,
        "p80_words": p80,
        "p85_words": p85,
        "is_non_english": is_non_en,
        "non_english_ratio": round(non_en_ratio, 3),
        "dominant_person": dominant_person,
        "avg_paragraphs": avg_paras,
        "median_paragraphs": med_paras,
        "single_para_pct": single_pct,
        "multi_para_pct": round(100.0 - single_pct, 1),
        "target_words_min": target_min,
        "target_words_max": target_max,
        "return_candidates": 4 if is_non_en else 2,
    }


def select_stratified_samples(clean_samples: list[dict[str, Any]], max_samples: int = 10) -> list[dict[str, Any]]:
    """Select 8-10 unique representative clean samples spanning short, median, and long."""
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for s in clean_samples:
        txt = str(s.get("text") or "").strip()
        if not txt:
            continue
        key = re.sub(r"\s+", " ", txt[:120].lower())
        if key in seen:
            continue
        seen.add(key)
        unique.append(s)

    if len(unique) <= max_samples:
        return sorted(unique, key=lambda x: int(x.get("words") or effective_word_count(str(x.get("text") or ""))))

    ordered = sorted(unique, key=lambda x: int(x.get("words") or effective_word_count(str(x.get("text") or ""))))
    n = len(ordered)
    picks: list[dict[str, Any]] = []
    used_idx: set[int] = set()
    for k in range(max_samples):
        idx = int(round(k * (n - 1) / max(1, max_samples - 1)))
        while idx in used_idx and idx + 1 < n:
            idx += 1
        if idx not in used_idx:
            used_idx.add(idx)
            picks.append(ordered[idx])
    return picks


def extract_voice_edit_signals(
    clean_samples: list[dict[str, Any]],
    raw_samples: list[str | dict[str, Any]] | None = None,
    max_edits: int = 6,
) -> list[dict[str, str]]:
    """Extract up to `max_edits` distinct `voice_edit` samples + edit_notes for Gen-2+ playbook distillation."""
    found: list[dict[str, str]] = []
    seen_keys: set[str] = set()

    sources: list[Any] = list(clean_samples or [])
    if raw_samples:
        sources.extend(raw_samples)

    for item in sources:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") or "")
        is_edit = item.get("source") == "voice_edit" or sid.startswith("edt_")
        if not is_edit:
            continue
        txt = str(item.get("text") or item.get("edited_text") or item.get("content") or "").strip()
        if not txt:
            continue
        base_id = re.sub(r"_w\d+$", "", sid) if sid else ""
        dedup_key = base_id or re.sub(r"\s+", " ", txt[:120].lower())
        if dedup_key in seen_keys:
            # Merge edit_note if the duplicate carried one we missed
            edit_note = str(item.get("edit_note") or "").strip()
            if edit_note:
                for prev in found:
                    if prev.get("_key") == dedup_key and not prev.get("edit_note"):
                        prev["edit_note"] = _pb_one_line(edit_note, 240)
            continue
        seen_keys.add(dedup_key)
        found.append({
            "_key": dedup_key,
            "text": _pb_clip(txt, 240),
            "edit_note": _pb_one_line(item.get("edit_note") or "", 240),
            "verdict": _pb_one_line(item.get("verdict") or "edited", 32),
        })
        if len(found) >= max_edits:
            break

    return [{k: v for k, v in rec.items() if k != "_key"} for rec in found]


def _pick_real_exemplars(
    clean_samples: list[dict[str, Any]],
    max_exemplars: int = MAX_EXEMPLARS,
) -> list[dict[str, str]]:
    strat = select_stratified_samples(clean_samples, max_samples=max_exemplars)
    out: list[dict[str, str]] = []
    for idx, s in enumerate(strat[:max_exemplars]):
        txt = str(s.get("text") or "").strip()
        wc = int(s.get("words") or effective_word_count(txt))
        out.append({
            "label": f"Sample {idx + 1} (~{wc}w)",
            "beat_breakdown": "Real corpus sample showing natural sentence length and framing.",
            "excerpt": _pb_clip(txt, MAX_EXEMPLAR_EXCERPT_CHARS),
        })
    return out


def build_fallback_playbook(
    clean_samples: list[dict[str, Any]],
    *,
    voice_id: str = "custom_voice",
    voice_desc: str = "",
    context_type: str = "post",
    interview_context: Any = None,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic statistical V2 playbook fallback so training NEVER fails if GPU JSON distillation hiccups."""
    st = stats or compute_corpus_stats(clean_samples)
    channel = infer_playbook_channel(voice_id=voice_id, voice_desc=voice_desc, context_type=context_type)
    tpl = PLAYBOOK_CHANNEL_TEMPLATES.get(channel, PLAYBOOK_CHANNEL_TEMPLATES["general"])
    norm_interview = normalize_interview_context(interview_context)

    desc = _pb_one_line(voice_desc, 260)
    purpose = (
        _pb_clip(f"{desc} ({channel.replace('_', ' ')}).", MAX_PURPOSE_CHARS)
        if desc
        else _pb_clip(f"{tpl['purpose']} Trained for {voice_id}.", MAX_PURPOSE_CHARS)
    )

    person = st["dominant_person"] if st["dominant_person"] != "auto" else tpl["recommended_params"]["person"]
    bullet_rules = list(tpl["bullet_prep_rules"])
    if person == "none":
        bullet_rules.append("Keep notes strictly impersonal third-person (no first-person 'I'/'we' framing; pass person='none').")
    elif person == "we":
        bullet_rules.append("Frame actions from team/company 'we' perspective unless a bullet specifies otherwise.")
    elif person == "I":
        bullet_rules.append("Frame observations in first-person 'I' perspective matching the author's direct voice.")
    if st["single_para_pct"] >= 75.0:
        bullet_rules.append(f"Keep drafts tight and single-block (~{st['median_words']} words median across corpus).")
    elif st["multi_para_pct"] >= 60.0:
        bullet_rules.append(f"Group notes into {max(2, st['median_paragraphs'])} clear beats matching the author's multi-paragraph flow (~{st['median_words']}w median).")

    rec_params = {
        "mode": tpl["recommended_params"]["mode"],
        "format": tpl["recommended_params"]["format"],
        "target_words_min": st["target_words_min"],
        "target_words_max": st["target_words_max"],
        "person": person,
        "return_candidates": st["return_candidates"],
        "temperature": tpl["recommended_params"]["temperature"],
    }

    return {
        "version": PLAYBOOK_VERSION,
        "channel": channel,
        "purpose": purpose,
        "anatomy": [dict(b) for b in tpl["anatomy"][:MAX_ANATOMY_BEATS]],
        "bullet_prep_rules": _pb_dedupe_strings(bullet_rules, max_items=MAX_BULLET_PREP_RULES, max_chars=240),
        "signature_moves": _pb_dedupe_strings(tpl["signature_moves"], max_items=MAX_SIGNATURE_MOVES, max_chars=200),
        "taboos": _pb_dedupe_strings(tpl["taboos"], max_items=MAX_TABOOS, max_chars=200),
        "exemplars": _pick_real_exemplars(clean_samples, MAX_EXEMPLARS),
        "recommended_params": rec_params,
        "interview_context": norm_interview,
        "custom_rules": [],
    }


def _extract_json_object_from_text(raw_text: str) -> dict[str, Any] | None:
    s = (raw_text or "").strip()
    if not s:
        return None
    # Strip accidental markdown code fences
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    first = s.find("{")
    last = s.rfind("}")
    if first != -1 and last > first:
        try:
            parsed = json.loads(s[first : last + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


def _ground_exemplar_excerpt(
    candidate_excerpt: str,
    sample_index: Any,
    stratified_samples: list[dict[str, Any]],
    all_clean_samples: list[dict[str, Any]],
    fallback_idx: int,
) -> tuple[str, int]:
    """Guarantee EVERY exemplar excerpt is a REAL verbatim clipped slice from the user's clean samples."""
    # 1. Explicit 1-based sample_index from Qwen3-4B into stratified_samples
    try:
        if sample_index is not None and not isinstance(sample_index, bool):
            idx_1 = int(sample_index)
            if 1 <= idx_1 <= len(stratified_samples):
                real_txt = str(stratified_samples[idx_1 - 1].get("text") or "").strip()
                if real_txt:
                    return _pb_clip(real_txt, MAX_EXEMPLAR_EXCERPT_CHARS), idx_1 - 1
    except Exception:
        pass

    # 2. Check if candidate_excerpt matches verbatim substring of any real clean sample
    cand_norm = re.sub(r"\s+", " ", (candidate_excerpt or "").strip())
    if len(cand_norm) >= 24:
        probe = cand_norm[:48].lower()
        for pool_idx, s in enumerate(all_clean_samples):
            real_txt = str(s.get("text") or "").strip()
            real_norm = re.sub(r"\s+", " ", real_txt).lower()
            if probe in real_norm:
                return _pb_clip(real_txt, MAX_EXEMPLAR_EXCERPT_CHARS), pool_idx

    # 3. Deterministic fallback to a real stratified sample (NEVER keep fabricated prose!)
    pool = stratified_samples or all_clean_samples
    if pool:
        pick_i = fallback_idx % len(pool)
        real_txt = str(pool[pick_i].get("text") or "").strip()
        if real_txt:
            return _pb_clip(real_txt, MAX_EXEMPLAR_EXCERPT_CHARS), pick_i
    return "", -1


_GENERIC_TEXTBOOK_RULE_RE = re.compile(
    r"\b(?:passive|active)\s+voice\b"
    r"|^(?:be|stay|keep\s+(?:it|writing|prose|sentences))\s+(?:clear|concise|authentic|engaging|direct|simple)(?:\s+and\s+(?:clear|concise|authentic|engaging|direct|simple))*\.?$"
    r"|^write\s+(?:clearly|concisely|authentically|directly)(?:\s+and\s+(?:clearly|concisely|directly))*\.?$",
    re.IGNORECASE,
)
_CTA_BEAT_RE = re.compile(r"\b(?:call[\s_-]*to[\s_-]*action|cta)\b", re.IGNORECASE)
_CLOSER_BEAT_RE = re.compile(
    r"\b(?:call[\s_-]*to[\s_-]*action|cta|closer|closing|sign[\s_-]*off|outro|wrap[\s_-]*up|"
    r"next\s+step|verdict|takeaway|conclusion|final\s+ask|low[\s_-]*friction\s+ask|punchline)\b",
    re.IGNORECASE,
)
_OPENER_BEAT_RE = re.compile(
    r"\b(?:hook|opener|opening|greeting|lead|headline|thesis|context\s+trigger|what\s+shipped|point\s+first)\b",
    re.IGNORECASE,
)
_CORPUS_CTA_CUE_RE = re.compile(
    r"\b(?:reply|dm\s+me|let\s+me\s+know|try\s+it|check\s+out|sign\s+up|book\s+a|schedule|"
    r"subscribe|drop\s+a\s+comment|tell\s+me|reach\s+out|click\s+here|grab\s+it|join\s+us)\b",
    re.IGNORECASE,
)


def _corpus_supports_cta(clean_samples: list[dict[str, Any]]) -> bool:
    texts = [str(s.get("text") or "").strip() for s in clean_samples if str(s.get("text") or "").strip()]
    if not texts:
        return False
    cta_hits = sum(1 for t in texts if _CORPUS_CTA_CUE_RE.search(t))
    return cta_hits >= 3 or (len(texts) >= 4 and (cta_hits / len(texts)) >= 0.25)


def _filter_generic_textbook_strings(items: list[str]) -> list[str]:
    return [it for it in items if not _GENERIC_TEXTBOOK_RULE_RE.search(it.strip())]


def _sanitize_anatomy_beats(
    anatomy: list[dict[str, str]],
    clean_samples: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], bool]:
    """Drop unsupported generic CTA beats and enforce strict narrative ordering (openers -> middle -> closers)."""
    has_cta = _corpus_supports_cta(clean_samples)
    filtered: list[dict[str, str]] = []
    for beat in anatomy:
        b_name = str(beat.get("beat") or "").strip()
        b_goal = str(beat.get("goal") or "").strip()
        if (not has_cta) and (_CTA_BEAT_RE.search(b_name) or _CTA_BEAT_RE.search(b_goal)):
            continue
        filtered.append(beat)

    openers: list[dict[str, str]] = []
    middle: list[dict[str, str]] = []
    closers: list[dict[str, str]] = []
    for beat in filtered:
        b_name = str(beat.get("beat") or "").strip()
        if _CLOSER_BEAT_RE.search(b_name) and not _OPENER_BEAT_RE.search(b_name):
            closers.append(beat)
        elif _OPENER_BEAT_RE.search(b_name):
            openers.append(beat)
        else:
            middle.append(beat)
    return openers + middle + closers, has_cta


def _filter_single_edit_quotes_from_moves(
    moves: list[str],
    clean_samples: list[dict[str, Any]],
    edit_signals: list[dict[str, str]],
) -> list[str]:
    """Do not promote a literal quoted phrase from a single voice_edit into signature_moves."""
    if not moves or not edit_signals:
        return moves
    edit_blobs = [
        f"{ed.get('text', '')} {ed.get('edit_note', '')}".lower()
        for ed in edit_signals
        if ed.get("text") or ed.get("edit_note")
    ]
    non_edit_texts = [
        str(s.get("text") or "").lower()
        for s in clean_samples
        if s.get("source") != "voice_edit" and not str(s.get("id") or "").startswith("edt_")
    ]
    kept: list[str] = []
    for mv in moves:
        quoted = [
            q.strip().lower()
            for m in re.finditer(r'"([^"\n]{4,80})"|\'([^\'\n]{4,80})\'', mv)
            for q in (m.group(1), m.group(2))
            if q and q.strip()
        ]
        drop = False
        for q in quoted:
            in_edits = any(q in eb for eb in edit_blobs)
            if in_edits:
                non_edit_hits = sum(1 for nt in non_edit_texts if q in nt)
                if non_edit_hits <= 1:
                    drop = True
                    break
        if not drop:
            kept.append(mv)
    return kept


def _sanitize_exemplar_beat_breakdown(
    beat_breakdown: str,
    real_excerpt: str,
    *,
    corpus_has_cta: bool,
) -> str:
    """Ensure exemplar beat_breakdown describes ONLY the beats actually present in THAT specific excerpt."""
    bb = _pb_one_line(beat_breakdown, 240)
    ex = (real_excerpt or "").strip()
    if not ex:
        return bb or "Real corpus sample showing natural sentence length and framing."

    sents = split_sentences(ex)
    n_sents = max(1, len(sents))
    ex_wc = effective_word_count(ex)
    ex_is_question = ex.rstrip().endswith("?")
    ex_has_cta = bool(_CORPUS_CTA_CUE_RE.search(ex) or ex_is_question)

    if not bb:
        return "Direct Question" if (n_sents == 1 and ex_is_question) else "Real corpus sample showing natural sentence length and framing."

    parts = [p.strip() for p in re.split(r"\s*(?:->|→|=>|\|)\s*", bb) if p.strip()]
    if len(parts) <= 1:
        if (not ex_has_cta) and _CTA_BEAT_RE.search(bb):
            return "Single-Beat Statement"
        return bb

    # Drop CTA beats that do not occur inside this excerpt
    cleaned_parts = [p for p in parts if not (_CTA_BEAT_RE.search(p) and (not ex_has_cta or not corpus_has_cta))]
    if not cleaned_parts:
        cleaned_parts = [parts[0]]

    # 1-sentence short excerpt -> MUST get 1 beat (never stamp a 3-4 beat chain onto a 1-sentence question!)
    if n_sents == 1 and ex_wc <= 28:
        if ex_is_question:
            q_beat = next((p for p in cleaned_parts if re.search(r"question|ask|prompt|query", p, re.I)), None)
            return q_beat or "Direct Question"
        return cleaned_parts[0]

    max_beats = max(1, min(len(cleaned_parts), n_sents + (1 if ex_wc >= 35 else 0)))
    return " -> ".join(cleaned_parts[:max_beats])


def sanitize_distilled_playbook(
    raw_output: str | dict[str, Any] | None,
    clean_samples: list[dict[str, Any]],
    *,
    voice_id: str = "custom_voice",
    voice_desc: str = "",
    context_type: str = "post",
    interview_context: Any = None,
    stratified_samples: list[dict[str, Any]] | None = None,
    stats: dict[str, Any] | None = None,
    edit_signals: list[dict[str, str]] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Validate, bound, ground real exemplars, and calibrate recommended_params against corpus stats.

    Returns `(playbook_dict, used_llm_json)`.
    """
    st = stats or compute_corpus_stats(clean_samples)
    strat = stratified_samples if stratified_samples is not None else select_stratified_samples(clean_samples, 10)
    eff_edits = edit_signals if edit_signals is not None else extract_voice_edit_signals(clean_samples)
    fallback = build_fallback_playbook(
        clean_samples,
        voice_id=voice_id,
        voice_desc=voice_desc,
        context_type=context_type,
        interview_context=interview_context,
        stats=st,
    )

    if isinstance(raw_output, dict):
        parsed = raw_output
    elif isinstance(raw_output, str):
        parsed = _extract_json_object_from_text(raw_output)
    else:
        parsed = None

    if not parsed:
        return fallback, False

    channel = infer_playbook_channel(
        voice_id=voice_id,
        voice_desc=voice_desc,
        context_type=context_type,
        explicit_channel=parsed.get("channel"),
    )
    tpl = PLAYBOOK_CHANNEL_TEMPLATES.get(channel, PLAYBOOK_CHANNEL_TEMPLATES["general"])

    purpose = _pb_clip(parsed.get("purpose") or fallback["purpose"], MAX_PURPOSE_CHARS) or fallback["purpose"]

    # Anatomy beats: sanitize unsupported CTA beats & enforce strict narrative ordering
    raw_anatomy = parsed.get("anatomy") if isinstance(parsed.get("anatomy"), list) else []
    anatomy: list[dict[str, str]] = []
    for item in raw_anatomy:
        if len(anatomy) >= MAX_ANATOMY_BEATS:
            break
        if isinstance(item, str):
            beat = _pb_one_line(item, 80)
            if beat:
                anatomy.append({"beat": beat, "goal": "", "typical_length": ""})
            continue
        if not isinstance(item, dict):
            continue
        beat = _pb_one_line(item.get("beat") or item.get("name") or item.get("stage") or "", 80)
        goal = _pb_one_line(item.get("goal") or item.get("purpose") or item.get("description") or "", 220)
        typical_length = _pb_one_line(item.get("typical_length") or item.get("length") or item.get("size") or "", 80)
        if not beat and not goal:
            continue
        anatomy.append({
            "beat": beat or f"Beat {len(anatomy) + 1}",
            "goal": goal,
            "typical_length": typical_length,
        })
    anatomy, corpus_has_cta = _sanitize_anatomy_beats(anatomy, clean_samples)
    if not anatomy:
        anatomy = fallback["anatomy"]

    bullet_prep_rules = _filter_generic_textbook_strings(
        _pb_dedupe_strings(parsed.get("bullet_prep_rules"), max_items=MAX_BULLET_PREP_RULES, max_chars=240)
    )
    if not bullet_prep_rules:
        bullet_prep_rules = fallback["bullet_prep_rules"]

    signature_moves = _filter_single_edit_quotes_from_moves(
        _filter_generic_textbook_strings(
            _pb_dedupe_strings(parsed.get("signature_moves"), max_items=MAX_SIGNATURE_MOVES, max_chars=200)
        ),
        clean_samples,
        eff_edits,
    )
    if not signature_moves:
        signature_moves = fallback["signature_moves"]

    taboos = _filter_generic_textbook_strings(
        _pb_dedupe_strings(parsed.get("taboos"), max_items=MAX_TABOOS, max_chars=200)
    )
    if not taboos:
        taboos = fallback["taboos"]

    # Ground exemplars strictly to REAL verbatim clean user samples (zero fabricated quotes!)
    raw_exemplars = parsed.get("exemplars") if isinstance(parsed.get("exemplars"), list) else []
    exemplars: list[dict[str, str]] = []
    used_excerpts: set[str] = set()
    for idx, item in enumerate(raw_exemplars):
        if len(exemplars) >= MAX_EXEMPLARS:
            break
        if not isinstance(item, dict):
            continue
        label = _pb_one_line(item.get("label") or item.get("title") or f"Example {len(exemplars) + 1}", 80)
        beat_breakdown = _pb_one_line(
            item.get("beat_breakdown") or item.get("beats") or item.get("structure") or "",
            240,
        )
        cand_excerpt = str(item.get("excerpt") or item.get("text") or "")
        real_excerpt, _ = _ground_exemplar_excerpt(
            cand_excerpt,
            item.get("sample_index"),
            strat,
            clean_samples,
            fallback_idx=idx,
        )
        if not real_excerpt or real_excerpt in used_excerpts:
            continue
        used_excerpts.add(real_excerpt)
        clean_bb = _sanitize_exemplar_beat_breakdown(
            beat_breakdown,
            real_excerpt,
            corpus_has_cta=corpus_has_cta,
        )
        exemplars.append({
            "label": label or f"Example {len(exemplars) + 1}",
            "beat_breakdown": clean_bb,
            "excerpt": real_excerpt,
        })
    if not exemplars:
        exemplars = fallback["exemplars"]

    # Recommended params calibrated to corpus p20-p85 word counts + non-EN candidate count
    raw_rp = parsed.get("recommended_params") if isinstance(parsed.get("recommended_params"), dict) else {}
    raw_mode = str(raw_rp.get("mode") or tpl["recommended_params"]["mode"]).strip().lower()
    mode = raw_mode if raw_mode in VALID_RECOMMENDED_MODES else "notes"

    fmt_val = _pb_one_line(raw_rp.get("format") or tpl["recommended_params"]["format"], 40).lower() or "auto"
    raw_person = str(raw_rp.get("person") or "").strip().lower()
    if st["dominant_person"] != "auto":
        person = st["dominant_person"]
    elif raw_person in VALID_RECOMMENDED_PERSONS:
        person = VALID_RECOMMENDED_PERSONS[raw_person]
    else:
        person = tpl["recommended_params"]["person"]

    try:
        temp_val = float(raw_rp.get("temperature", tpl["recommended_params"]["temperature"]))
        if not math.isfinite(temp_val):
            temp_val = float(tpl["recommended_params"]["temperature"])
    except Exception:
        temp_val = float(tpl["recommended_params"]["temperature"])
    temp_val = round(max(0.05, min(1.5, temp_val)), 2)

    recommended_params = {
        "mode": mode,
        "format": fmt_val,
        "target_words_min": st["target_words_min"],
        "target_words_max": st["target_words_max"],
        "person": person,
        "return_candidates": 4 if st["is_non_english"] else 2,
        "temperature": temp_val,
    }

    pb = {
        "version": PLAYBOOK_VERSION,
        "channel": channel,
        "purpose": purpose,
        "anatomy": anatomy,
        "bullet_prep_rules": bullet_prep_rules,
        "signature_moves": signature_moves,
        "taboos": taboos,
        "exemplars": exemplars,
        "recommended_params": recommended_params,
        "interview_context": normalize_interview_context(interview_context),
        "custom_rules": [],
    }
    return pb, True


def render_playbook_markdown(
    playbook: dict[str, Any],
    *,
    voice_id: str = "custom_voice",
    generation: int = 1,
) -> str:
    """Render agent-ready Markdown skill matching `renderPlaybookMarkdown` in `prosode-site/src/playbook.js`."""
    slug = _pb_one_line(voice_id or "custom_voice", 64)
    gen = max(1, int(generation or 1))
    channel = str(playbook.get("channel") or "general")
    purpose = str(playbook.get("purpose") or "")

    lines: list[str] = [
        f"# Voice Playbook: {slug}",
        "",
        f"Channel: `{channel}` | Generation: `Gen {gen}` | Purpose: {purpose}",
        "",
        "## How to Structure Notes",
    ]

    interview_txt = format_interview_context_text(playbook.get("interview_context"))
    if interview_txt:
        lines.append(f"- **Workflow context:** {interview_txt}")
    for rule in playbook.get("bullet_prep_rules") or []:
        lines.append(f"- {rule}")
    lines.append(
        "- **Pre-RLHF rendering guardrails:** Write `notes` as choppy 5-12 word telegraphic fragments (never pre-written full sentences, which cause verbatim echoing); include an explicit subject (`I`, `you`, `they`, or exact name) on every bullet so POV never flips; define unfamiliar product/brand names or jargon in `glossary`; and inspect `faithfulness.issues` / `dropped_bullets` before delivering (use an alt candidate from `return_candidates` or `revise_in_voice` if anything dropped)."
    )

    lines.extend(["", "## Post Anatomy"])
    for idx, beat in enumerate(playbook.get("anatomy") or []):
        if not isinstance(beat, dict):
            continue
        b_name = str(beat.get("beat") or f"Beat {idx + 1}")
        len_part = f" ({beat['typical_length']})" if beat.get("typical_length") else ""
        goal_part = f": {beat['goal']}" if beat.get("goal") else ""
        lines.append(f"{idx + 1}. **{b_name}**{len_part}{goal_part}")

    lines.extend(["", "## Signature Moves & Taboos"])
    moves = playbook.get("signature_moves") or []
    if moves:
        lines.append("**Do:**")
        for m in moves:
            lines.append(f"- {m}")
    taboos = playbook.get("taboos") or []
    if taboos:
        lines.append("**Avoid:**")
        for t in taboos:
            lines.append(f"- {t}")

    lines.extend(["", "## Structural Exemplars"])
    exemplars = playbook.get("exemplars") or []
    if exemplars:
        for ex in exemplars:
            if not isinstance(ex, dict):
                continue
            label = str(ex.get("label") or "Example")
            bb = str(ex.get("beat_breakdown") or "").strip()
            lines.append(f"- **{label}** ({bb})" if bb else f"- **{label}**")
            excerpt = str(ex.get("excerpt") or "").strip()
            if excerpt:
                clean_excerpt = re.sub(r"\s+", " ", excerpt)
                lines.append(f"  > {clean_excerpt}")
    else:
        lines.append("- Exemplars will be distilled automatically from your corpus on the next training run.")

    rp = playbook.get("recommended_params") or {}
    min_w = rp.get("target_words_min")
    max_w = rp.get("target_words_max")
    if min_w is not None and max_w is not None:
        words_range = f"{min_w}-{max_w} words"
    elif max_w is not None:
        words_range = f"<= {max_w} words"
    else:
        words_range = "auto"

    lines.extend([
        "",
        "## Recommended draft_in_voice Params",
        f'- `mode`: `"{rp.get("mode", "notes")}"` | `format`: `"{rp.get("format", "auto")}"` | `person`: `"{rp.get("person", "auto")}"`',
        f'- `target_words`: {words_range} | `return_candidates`: `{rp.get("return_candidates", 2)}` | `temperature`: `{rp.get("temperature", 0.84)}`',
    ])

    lines.extend(["", "## Custom Rules"])
    custom_rules = playbook.get("custom_rules") or []
    if custom_rules:
        for rule in custom_rules:
            lines.append(f"- {rule}")
    else:
        lines.append(
            "- No custom rules saved yet. Add persistent structural rules via `update_voice_playbook` or `save_voice_edit(playbook_rule=...)`."
        )

    return "\n".join(lines)[:MAX_PLAYBOOK_MARKDOWN_CHARS]


def distill_voice_playbook_gpu(
    mdl: Any,
    tok: Any,
    device: str,
    clean_samples: list[dict[str, Any]],
    *,
    voice_id: str,
    voice_desc: str,
    context_type: str = "post",
    interview_context: Any = None,
    raw_samples: list[str | dict[str, Any]] | None = None,
    generation: int = 1,
) -> tuple[dict[str, Any], str, str]:
    """Distill structured Cloud Voice Playbook using the already-loaded `Qwen/Qwen3-4B` (~4-6s on H200).

    Wrapped in `try/except` with deterministic statistical fallback so training NEVER fails.
    Returns `(playbook_dict, playbook_markdown, source_tag)`.
    """
    stats = compute_corpus_stats(clean_samples)
    strat = select_stratified_samples(clean_samples, max_samples=10)
    edit_signals = extract_voice_edit_signals(clean_samples, raw_samples=raw_samples, max_edits=6)

    try:
        import torch

        t0 = time.time()
        inferred_ch = infer_playbook_channel(voice_id=voice_id, voice_desc=voice_desc, context_type=context_type)
        interview_txt = format_interview_context_text(normalize_interview_context(interview_context))

        prompt_parts: list[str] = [
            f"Voice ID: {voice_id}",
            f"Voice Description: {_pb_one_line(voice_desc, 360)}",
            f"Context Type / Format: {context_type} (inferred channel: {inferred_ch})",
            (
                f"Corpus Stats: n={stats['n_samples']}, median_words={stats['median_words']}, "
                f"p20={stats['p20_words']}, p80={stats['p80_words']}, p85={stats['p85_words']}, "
                f"non_english={stats['is_non_english']}, dominant_person={stats['dominant_person']}, "
                f"avg_paragraphs={stats['avg_paragraphs']}, single_para_pct={stats['single_para_pct']}%"
            ),
        ]
        if interview_txt:
            prompt_parts.append(f"Onboarding Interview Context: {interview_txt[:600]}")

        prompt_parts.append("\nRepresentative Author Samples (short -> long):")
        for idx, s in enumerate(strat, start=1):
            wc = int(s.get("words") or effective_word_count(str(s.get("text") or "")))
            excerpt = _pb_clip(str(s.get("text") or ""), 280).replace("\n", " ")
            prompt_parts.append(f"[{idx}] (~{wc}w): {excerpt}")

        if edit_signals:
            prompt_parts.append("\nUser Approved Edits (voice_edits — infer structural preferences & taboos from these):")
            for idx, ed in enumerate(edit_signals, start=1):
                note_part = f" | edit_note: {ed['edit_note']}" if ed.get("edit_note") else ""
                prompt_parts.append(f"[edit {idx}] ({ed.get('verdict', 'edited')}{note_part}): {ed['text']}")

        prompt_parts.append("\nOutput ONLY the valid JSON playbook object:")
        usr_prompt = "\n".join(prompt_parts)

        rendered_prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYS_DISTILL_PLAYBOOK}, {"role": "user", "content": usr_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tok([rendered_prompt], return_tensors="pt", truncation=True, max_length=3072).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen_ids = mdl.generate(
                **enc,
                max_new_tokens=950,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        raw_out = tok.decode(gen_ids[0, in_len:], skip_special_tokens=True).strip()
        del enc, gen_ids

        playbook, used_llm = sanitize_distilled_playbook(
            raw_out,
            clean_samples,
            voice_id=voice_id,
            voice_desc=voice_desc,
            context_type=context_type,
            interview_context=interview_context,
            stratified_samples=strat,
            stats=stats,
            edit_signals=edit_signals,
        )
        source_tag = "gpu_qwen3_4b" if used_llm else "fallback_stats"
        md = render_playbook_markdown(playbook, voice_id=voice_id, generation=generation)
        print(
            f"[PlaybookDistill] source={source_tag} channel={playbook['channel']} "
            f"beats={len(playbook['anatomy'])} rules={len(playbook['bullet_prep_rules'])} "
            f"exemplars={len(playbook['exemplars'])} edits_used={len(edit_signals)} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
        return playbook, md, source_tag
    except Exception as exc:
        print(f"[PlaybookDistill] warning (using deterministic fallback): {exc}", flush=True)
        playbook = build_fallback_playbook(
            clean_samples,
            voice_id=voice_id,
            voice_desc=voice_desc,
            context_type=context_type,
            interview_context=interview_context,
            stats=stats,
        )
        md = render_playbook_markdown(playbook, voice_id=voice_id, generation=generation)
        return playbook, md, "fallback_stats"


def extract_notes_and_distill_playbook_gpu(
    clean_samples: list[dict[str, Any]],
    *,
    voice_id: str,
    voice_desc: str,
    context_type: str = "post",
    interview_context: Any = None,
    raw_samples: list[str | dict[str, Any]] | None = None,
    generation: int = 1,
    batch_size: int = 96,
) -> tuple[list[str], dict[str, Any], str, str]:
    """Load `Qwen/Qwen3-4B` ONCE for Stage 1: choppy lossless notes + Cloud Voice Playbook distillation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    texts = [str(s.get("text") or "") for s in clean_samples]
    if not texts:
        fb = build_fallback_playbook(
            clean_samples,
            voice_id=voice_id,
            voice_desc=voice_desc,
            context_type=context_type,
            interview_context=interview_context,
        )
        return [], fb, render_playbook_markdown(fb, voice_id=voice_id, generation=generation), "fallback_stats"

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
        clipped = (t or "")[:2400]
        wc = effective_word_count(clipped)
        non_en_or_cjk = is_cjk_heavy(clipped) or is_likely_non_english(clipped)
        if wc > 140:
            nt = 340 if non_en_or_cjk else 280
        elif wc > 75:
            nt = 260 if non_en_or_cjk else 220
        else:
            nt = 220 if is_cjk_heavy(clipped) else 175
        jobs.append((SYS_CHOPPY_LOSSLESS_NOTES, f"Extract choppy lossless fact bullets:\n\n{clipped}", nt))

    raw_outputs = _run_qwen3_4b_batched(mdl, tok, device, jobs, batch_size=batch_size, label=f"ChoppyNotes-{voice_id}")
    notes = [ensure_anchors_in_notes(orig_txt, raw) for orig_txt, raw in zip(texts, raw_outputs)]

    playbook, playbook_md, playbook_source = distill_voice_playbook_gpu(
        mdl,
        tok,
        device,
        clean_samples,
        voice_id=voice_id,
        voice_desc=voice_desc,
        context_type=context_type,
        interview_context=interview_context,
        raw_samples=raw_samples,
        generation=generation,
    )

    del mdl, tok
    _free_gpu()
    return notes, playbook, playbook_md, playbook_source


def compute_v2_training_schedule(
    base_pool_size: int,
    *,
    n_clean: int | None = None,
    explicit_epochs: int | None = None,
    bsz: int = 4,
    base_grad_accum: int | None = None,
    target_steps: int = 52,
    min_target_steps: int = 42,
    max_target_steps: int = 64,
) -> dict[str, Any]:
    """Compute Prosode V2 anti-overfit pure-user epoch/step schedule.

    - NEVER duplicates base user samples (`pool_repeat = 1` always; only `voice_edit` gets 2x + 30% shuffled view).
    - Strictly caps epochs: 3 epochs when `n_clean < 110`, 2 epochs when `n_clean >= 110`.
    - Batching: `bsz=4, grad_accum=1` (`eff_bsz=4`) when `n_clean < 60`; `bsz=4, grad_accum=2` (`eff_bsz=8`) when `n_clean >= 60`.
    - Regularized LoRA capacity & LR so small/medium corpora land in healthy `0.35-0.70` train_loss without verbatim memorization:
      `r=16, alpha=32, lr=4.5e-5` when `n_clean < 55`; `r=16, alpha=32, lr=6.5e-5` when `55 <= n_clean < 60`;
      `r=32, alpha=64, lr=7.5e-5` when `60 <= n_clean < 110`; `r=32, alpha=64, lr=9.0e-5` when `n_clean >= 110`.
    """
    pool_n = max(1, int(base_pool_size))
    eff_n = max(1, int(n_clean if n_clean is not None else pool_n))
    pool_repeat = 1
    if base_grad_accum is not None:
        grad_accum = max(1, int(base_grad_accum))
    else:
        grad_accum = 1 if eff_n < 60 else 2

    eff_bsz = bsz * grad_accum
    steps_per_epoch = max(1, math.ceil(pool_n / eff_bsz))
    if explicit_epochs is not None:
        epochs = max(1, int(explicit_epochs))
    else:
        epochs = 3 if eff_n < 110 else 2
    total_steps = steps_per_epoch * epochs
    if eff_n < 55:
        recommended_lr = 4.5e-5
    elif eff_n < 60:
        recommended_lr = 6.5e-5
    elif eff_n < 110:
        recommended_lr = 7.5e-5
    else:
        recommended_lr = 9.0e-5
    recommended_lora_r = 16 if eff_n < 60 else 32
    recommended_lora_alpha = recommended_lora_r * 2

    return {
        "bsz": bsz,
        "grad_accum": grad_accum,
        "eff_bsz": eff_bsz,
        "pool_repeat": pool_repeat,
        "steps_per_epoch": steps_per_epoch,
        "epochs": epochs,
        "total_steps": total_steps,
        "target_steps": total_steps,
        "learning_rate": recommended_lr,
        "lora_r": recommended_lora_r,
        "lora_alpha": recommended_lora_alpha,
    }


def _count_note_bullets(notes_text: str) -> int:
    return sum(1 for ln in (notes_text or "").splitlines() if ln.lstrip().startswith("- "))


def build_v2_sft_pool(
    clean_samples: list[dict[str, Any]],
    user_notes: list[str],
    *,
    voice_desc: str,
    default_fmt: str = "post",
    seed: int = 2026,
    pre2022: list[dict[str, Any]] | None = None,
    explicit_epochs: int | None = None,
    shuffle_ratio: float = 0.30,
) -> dict[str, Any]:
    """Build Prosode V2 pure-user SFT pool: ordered notes + 2x voice_edit + 30% shuffled bullet view."""
    rng = random.Random(int(seed) + 1337)
    base_examples: list[dict[str, str]] = []

    if pre2022:
        for r in pre2022:
            base_examples.append(
                {"prompt": build_prompt(r["notes"], VOICE_PRE2022, r["words"], fmt="editorial"), "target": r["text"]}
            )

    # Track base edit IDs so worker-duplicated `_w1`/`_w2` voice_edits stay 2x (never 4x),
    # while single `source == "voice_edit"` rows get 2x upsampling here.
    edit_base_counts: dict[str, int] = {}
    for s in clean_samples:
        sid = str(s.get("id") or "")
        if s.get("source") == "voice_edit" or sid.startswith("edt_"):
            base_id = re.sub(r"_w\d+$", "", sid) if sid else str(s.get("text") or "")[:80]
            edit_base_counts[base_id] = edit_base_counts.get(base_id, 0) + 1

    eligible_shuffle_indices: list[int] = []
    voice_edit_rows = 0
    for idx, (s, notes) in enumerate(zip(clean_samples, user_notes)):
        s_fmt = s.get("format") or default_fmt
        ex = {"prompt": build_prompt(notes, voice_desc, s["words"], fmt=s_fmt), "target": s["text"]}
        sid = str(s.get("id") or "")
        is_edit = s.get("source") == "voice_edit" or sid.startswith("edt_")
        if is_edit:
            voice_edit_rows += 1
            base_id = re.sub(r"_w\d+$", "", sid) if sid else str(s.get("text") or "")[:80]
            weight = 1 if edit_base_counts.get(base_id, 1) >= 2 else 2
        else:
            weight = 1
        for _ in range(weight):
            base_examples.append(ex)
        if _count_note_bullets(notes) >= 3:
            eligible_shuffle_indices.append(idx)

    # Add 30% shuffled bullet-order view across eligible multi-bullet (>=3 bullets) user samples
    shuffled_pairs = 0
    if eligible_shuffle_indices and shuffle_ratio > 0.0:
        n_shuf = max(1, int(round(len(eligible_shuffle_indices) * shuffle_ratio)))
        n_shuf = min(len(eligible_shuffle_indices), n_shuf)
        chosen_indices = sorted(rng.sample(eligible_shuffle_indices, n_shuf))
        for idx in chosen_indices:
            s = clean_samples[idx]
            notes = user_notes[idx]
            shuf_notes = shuffle_note_bullets(notes, rng)
            if shuf_notes != notes:
                s_fmt = s.get("format") or default_fmt
                base_examples.append(
                    {"prompt": build_prompt(shuf_notes, voice_desc, s["words"], fmt=s_fmt), "target": s["text"]}
                )
                shuffled_pairs += 1

    schedule = compute_v2_training_schedule(
        len(base_examples),
        n_clean=len(clean_samples),
        explicit_epochs=explicit_epochs,
        bsz=4,
    )
    sft_examples = list(base_examples)
    return {
        "sft_examples": sft_examples,
        "base_pool_size": len(base_examples),
        "shuffled_pairs": shuffled_pairs,
        "voice_edit_rows": voice_edit_rows,
        "voice_edits_count": len(edit_base_counts),
        "schedule": schedule,
    }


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
    explicit_lora_r = int(job["lora_r"]) if job.get("lora_r") is not None else None
    explicit_lora_alpha = int(job["lora_alpha"]) if job.get("lora_alpha") is not None else None
    lora_dropout = float(job.get("lora_dropout", 0.10))
    weight_decay = float(job.get("weight_decay", 0.02))
    explicit_epochs = int(job["epochs"]) if job.get("epochs") is not None else None
    explicit_lr = float(job["learning_rate"]) if job.get("learning_rate") is not None else None
    max_seq_len = int(job.get("max_seq_len", 832 if LOW_VRAM else DEFAULT_MAX_SEQ_LEN))
    seed = int(job.get("seed", 2026))
    n_cc = int(job.get("pre2022_cc", 0))
    n_c4 = int(job.get("pre2022_c4", 0))
    interview_context = job.get("interview_context")
    if interview_context is None and os.environ.get("PROSODE_INTERVIEW_CONTEXT", "").strip():
        interview_context = os.environ["PROSODE_INTERVIEW_CONTEXT"].strip()
    gen_match = re.search(r"_gen(\d+)", target_adapter_key, re.IGNORECASE)
    generation = int(gen_match.group(1)) if gen_match else int(job.get("generation") or 1)
    upload_r2 = bool(job.get("r2_upload", has_r2_credentials()))
    sandbox_id = str(job.get("sandbox_id") or os.environ.get("DAYTONA_SANDBOX_ID") or "")

    work_dir = Path(job.get("work_dir") or f"/tmp/prosode_train_{job_id}")
    adapter_dir = Path(job.get("output_dir") or (work_dir / "adapter"))

    try:
        # ---- Stage 1: Cleaning, Choppy Notes & GPU Cloud Voice Playbook Distillation ----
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
        min_clean_samples = max(1, int(os.environ.get("PROSODE_MIN_CLEAN_SAMPLES", "20")))
        if len(clean_samples) < min_clean_samples:
            raise ValueError(
                f"Only {len(clean_samples)} clean self-contained samples survived Zero-Orphan Cleanroom "
                f"(raw={clean_report['raw_count']}, reasons={clean_report['reasons']}). "
                f"Provide at least {min_clean_samples} clean writing samples without orphan media/quote/CTA fragments."
            )

        pre2022 = load_or_build_pre2022_foundation(n_cc=n_cc, n_c4=n_c4) if (n_cc + n_c4) > 0 else []
        user_notes, playbook_obj, playbook_md, playbook_source = extract_notes_and_distill_playbook_gpu(
            clean_samples,
            voice_id=voice_id,
            voice_desc=voice_desc,
            context_type=fmt,
            interview_context=interview_context,
            raw_samples=raw_samples,
            generation=generation,
            batch_size=96,
        )

        # Prosode V2 Pure-User Recipe: 0 wire-news passages, 100% pure user choppy lossless notes
        # + 2x voice_edit weighting + 30% shuffled bullet-order view + adaptive ~45-62 step budget
        pool_info = build_v2_sft_pool(
            clean_samples,
            user_notes,
            voice_desc=voice_desc,
            default_fmt=fmt,
            seed=seed,
            pre2022=pre2022,
            explicit_epochs=explicit_epochs,
        )
        sft_examples = pool_info["sft_examples"]
        shuffled_pairs = pool_info["shuffled_pairs"]
        voice_edits_count = int(pool_info.get("voice_edits_count", 0))
        schedule = pool_info["schedule"]
        bsz = schedule["bsz"]
        grad_accum = schedule["grad_accum"]
        if LOW_VRAM:
            # One sample at a time on an 8 GB GPU while preserving the exact V2 eff_bsz & step budget
            bsz, grad_accum = 1, int(schedule["eff_bsz"])
        epochs = schedule["epochs"]
        target_steps = schedule["target_steps"]
        pool_repeat = schedule["pool_repeat"]
        lr = explicit_lr if explicit_lr is not None else float(schedule["learning_rate"])
        lora_r = explicit_lora_r if explicit_lora_r is not None else int(schedule["lora_r"])
        lora_alpha = explicit_lora_alpha if explicit_lora_alpha is not None else int(schedule["lora_alpha"])
        upsample = pool_repeat

        prose_pct = 0.0
        print(
            f"[daytona-train] recipe={PROSODE_V2_RECIPE} voice={voice_id} base={base_model} "
            f"r={lora_r}/{lora_alpha} dropout={lora_dropout} wd={weight_decay} lr={lr} "
            f"bsz={bsz}x{grad_accum} (eff_bsz={schedule['eff_bsz']}) "
            f"epochs={epochs} total_steps={schedule['total_steps']} "
            f"pool_repeat={pool_repeat} shuffled_pairs={shuffled_pairs} voice_edits={voice_edits_count} "
            f"pre2022_samples={len(pre2022)} user_samples={len(clean_samples)} "
            f"total_sft={len(sft_examples)} playbook={playbook_source}",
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
                "pre2022_samples": len(pre2022),
                "shuffled_pairs": shuffled_pairs,
                "voice_edits_count": voice_edits_count,
                "epochs": epochs,
                "target_steps": target_steps,
                "total_steps": schedule["total_steps"],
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
            "lora_dropout": lora_dropout,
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
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        total_steps = max(math.ceil(len(encoded) / (bsz * grad_accum)) * epochs, 1)
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)

        model.train()
        gstep = 0
        final_loss = 0.0
        epochs_completed = 0
        early_stop_loss_floor = float(job.get("early_stop_loss_floor", 0.42))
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
                    tok_loss = torch.nn.functional.cross_entropy(
                        out.logits[0].float(), lbl[0, keep + 1], reduction="none"
                    )
                    # Gentle 1.35x opener loss weight on the first 24 target tokens (matching V2 bf16 path)
                    target_pos = torch.arange(1, tok_loss.numel() + 1, device=device)
                    weights = torch.where(
                        target_pos <= 24,
                        torch.tensor(1.35, device=device, dtype=tok_loss.dtype),
                        torch.ones_like(tok_loss),
                    )
                    loss = (tok_loss * weights).sum() / weights.sum().clamp_min(1.0)
                    lv = float(loss.detach().cpu())
                    (loss / grad_accum).backward()
                    del out, embeds, keep, tok_loss, target_pos, weights, loss, inp, att, lbl
                    torch.cuda.empty_cache()  # hand cached blocks back so other apps on an 8 GB card keep their VRAM
                else:
                    out = model(input_ids=inp, attention_mask=att)
                    # Gentle 1.35x opener loss weight on the first 24 target tokens so the LoRA owns Sentence 1
                    # instead of letting Qwen3.5's 2025/2026 web-AI opener prior fire cold after 'Post:\n'.
                    shift_logits = out.logits[:, :-1, :].contiguous()
                    shift_labels = lbl[:, 1:].contiguous()
                    tok_loss = torch.nn.functional.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).view(shift_labels.shape)
                    valid_mask = (shift_labels != -100)
                    target_pos = torch.cumsum(valid_mask.to(torch.long), dim=1)
                    weights = torch.where(
                        valid_mask & (target_pos <= 24),
                        torch.tensor(1.35, device=device, dtype=tok_loss.dtype),
                        valid_mask.to(tok_loss.dtype),
                    )
                    loss = (tok_loss * weights).sum() / weights.sum().clamp_min(1.0)
                    lv = float(loss.detach().cpu())
                    (loss / grad_accum).backward()
                    del out, shift_logits, shift_labels, tok_loss, valid_mask, target_pos, weights, loss, inp, att, lbl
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
            epochs_completed = ep + 1
            # Anti-memorization guard: if epoch mean loss already dropped into the sweet spot (<0.42),
            # stop cleanly before an extra pass crushes loss toward 0.05 and causes verbatim echo.
            if (
                explicit_epochs is None
                and early_stop_loss_floor > 0.0
                and epochs_completed >= 2
                and (ep + 1) < epochs
                and final_loss <= early_stop_loss_floor
            ):
                print(
                    f"[{voice_id}] Anti-memorization early stop after ep {epochs_completed}/{epochs} "
                    f"(loss={final_loss:.4f} <= {early_stop_loss_floor:.2f}, steps={gstep})",
                    flush=True,
                )
                break
        epochs = epochs_completed or epochs
        total_steps = gstep or total_steps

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
            "lora_dropout": lora_dropout,
            "weight_decay": weight_decay,
            "learning_rate": lr,
            "epochs": epochs,
            "bsz": bsz,
            "grad_accum": grad_accum,
            "eff_bsz": bsz * grad_accum,
            "target_steps": target_steps,
            "total_steps": total_steps,
            "max_seq_len": max_seq_len,
            "clean_samples": len(clean_samples),
            "pre2022_samples": len(pre2022),
            "shuffled_pairs": shuffled_pairs,
            "voice_edits_count": voice_edits_count,
            "upsample_factor": upsample,
            "mix_ai_div_pct": prose_pct,
            "mix_tele_pct": round(100.0 - prose_pct, 1),
            "final_loss": final_loss,
            "train_seconds": train_secs,
            "playbook_source": playbook_source,
            "playbook": playbook_obj,
            "playbook_markdown": playbook_md,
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
            "pre2022_samples": len(pre2022),
            "shuffled_pairs": shuffled_pairs,
            "voice_edits_count": voice_edits_count,
            "epochs": epochs,
            "target_steps": target_steps,
            "total_steps": total_steps,
            "learning_rate": lr,
            "lora_dropout": lora_dropout,
            "weight_decay": weight_decay,
            "clean_reasons": clean_report["reasons"],
            "final_loss": final_loss,
            "train_seconds": train_secs,
            "total_seconds": total_secs,
            "playbook_source": playbook_source,
            "playbook": playbook_obj,
            "playbook_json": playbook_obj,
            "playbook_markdown": playbook_md,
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

    if "interview_context" not in job and os.environ.get("PROSODE_INTERVIEW_CONTEXT", "").strip():
        raw_ic = os.environ["PROSODE_INTERVIEW_CONTEXT"].strip()
        parsed_ic = normalize_interview_context(raw_ic)
        if parsed_ic is not None:
            job["interview_context"] = parsed_ic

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
