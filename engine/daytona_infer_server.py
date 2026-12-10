#!/usr/bin/env python3
"""Prosode 100% Daytona Cold-On-Demand Multi-LoRA Inference Server (`daytona_infer_server.py`).

Lightweight FastAPI server designed to run inside a Daytona GPU sandbox (1x L40S / H100 / H200)
on port `8000` with cold-by-default (`$0/hr` idle) lifecycle:
  - `WARM_INFERENCE=false` (default): Daytona sandbox created with `autoStopInterval=5` (or 10) min.
  - `WARM_INFERENCE=true`: 1-flag flip sets `autoStopInterval=0` to keep the GPU sandbox warm.

Capabilities:
  - Loads pure pre-RLHF base model ONLY (`Qwen/Qwen3.5-9B-Base` default, `google/gemma-4-E4B` optional).
  - Primary engine: vLLM `AsyncLLMEngine` (`enable_lora=True`, `max_lora_rank=32`, `max_loras=16`,
    `max_model_len=32768`, `enable_prefix_caching=True`).
  - Automatic fallback: `transformers` + `peft` with `ZeroTellLogitsProcessor(damp_strength=0.0)`
    if `PROSODE_INFER_BACKEND=transformers` or `vllm` is not installed.
  - Dynamic Cloudflare R2 (`prosode-adapters`) -> local SSD adapter caching (`/tmp/prosode_adapters/`)
    with lock-protected atomic extraction and per-request `adapter_load_ms` timing.
  - Enforces Law 4 (`damp=0.0`, NO AntiPeak), hard Zero-Tell token ban, 32k context guard,
    and Cond D+ `K=4` 1-to-1 translation + anti-copy / zero-hallucination guard selection
    with automatic legacy v1 adapter detection via `prosode_meta.json` (`cleanroom.py`).
  - Exposes `GET /health` and `POST /infer` authenticated via `Authorization: Bearer <PROSODE_INTERNAL_SECRET>`
    (or `X-Prosode-Secret: <PROSODE_INTERNAL_SECRET>` when proxied behind Daytona preview headers).

Run inside Daytona sandbox:
  uvicorn daytona_infer_server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import hmac
import inspect
import io
import json
import math
import os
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cleanroom import (  # noqa: E402
    ALLOWED_PURE_BASE_MODELS,
    DEFAULT_BASE_MODEL,
    DEFAULT_DECODE_CONFIG,
    HUMAN_FAITHFUL_V3_RECIPE,
    MAX_MODEL_LEN,
    TRANSLATION_STOP_SEQUENCES,
    TRANSLATOR_RECIPE_VERSION,
    V2_TRANSLATOR_RECIPE,
    VOICE_PRE2022,
    ZERO_TELL_BAD_WORDS,
    ZERO_TELL_PUNCT_BAD_WORDS,
    ZeroTellLogitsProcessor,
    _faithfulness_summary,
    apply_atomic_replacements,
    audit_faithfulness_1to1,
    build_prompt,
    build_revise_span_prompt,
    build_telegraphic_prompt,
    build_translate_prompt,
    build_vllm_logit_bias,
    clean_generated_text,
    compute_translation_max_tokens,
    enforce_context_budget,
    ensure_anchors_in_notes,
    extract_forbidden_terms_from_feedback,
    format_glossary_block,
    infer_input_structure,
    locate_target_span,
    select_best_candidate,
    select_best_translation_candidate,
    strip_prose_to_choppy_notes,
    validate_pure_base_model,
)

SERVICE_NAME = "prosode-daytona-infer"
DEFAULT_R2_BUCKET = "prosode-adapters"
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
LOCAL_ADAPTER_CACHE = Path(os.environ.get("PROSODE_ADAPTER_CACHE", "/tmp/prosode_adapters"))
ALLOWED_INFER_MODES = ("auto", "translate", "facts")


def read_adapter_meta(adapter_dir: Path | None) -> dict[str, Any]:
    """Read `prosode_meta.json` from an unpacked adapter directory (empty dict for legacy/none)."""
    if adapter_dir is None:
        return {}
    meta_path = adapter_dir / "prosode_meta.json"
    if not meta_path.is_file():
        return {}
    try:
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _looks_like_bullet_list(text: str) -> bool:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return False
    bullet_lines = sum(1 for ln in lines if re.match(r"^(?:[-*\u2022]|\d+[.)])\s+", ln))
    return (bullet_lines / len(lines)) >= 0.5


def _resolve_prompt_and_mode(
    *,
    is_v2_translator: bool = False,
    recipe_version: str = HUMAN_FAITHFUL_V3_RECIPE,
    mode: str,
    source_text: str | None,
    facts: str | None,
    prompt: str | None,
    voice_description: str,
    target_words: int | None,
    fmt: str,
    context: str | None,
    glossary: dict[str, str] | list[str] | str | None = None,
    fallback_format: str = "post",
) -> tuple[str, str, str, str, int]:
    """Build the exact prompt matching the adapter recipe & request mode.

    - `human_faithful_v3` (default): Information-Bottleneck routing. Innately infers structure
      (tagline, title, subtitle, email, or prose) from the input when `fmt="auto"`, strips any
      full prose `source_text` down to choppy lossless shorthand notes (100% anchors preserved,
      no arbitrary bullet cap), and attaches optional `glossary` term clarifications so ZERO AI
      syntax ever enters the voice LoRA's KV cache.
    - `translator_1to1_d_plus_v1` (v2): Preserved for backwards compatibility with existing v2 adapters.
    - `v1_legacy`: Preserved for legacy v1 sparse-note adapters.
    """
    norm_mode = (mode or "auto").strip().lower()
    if norm_mode not in ALLOWED_INFER_MODES and norm_mode != "notes":
        raise ValueError(f"Unsupported mode '{mode}'. Use one of: {', '.join(ALLOWED_INFER_MODES)}.")

    eff_source = (source_text or "").strip() or None
    eff_facts = (facts or "").strip() or None
    eff_prompt = (prompt or "").strip() or None

    if eff_prompt:
        audit_src = eff_source or eff_facts or eff_prompt
        tw = int(target_words) if (target_words and int(target_words) > 0) else max(4, len(audit_src.split()))
        return eff_prompt, "raw_prompt", audit_src, eff_facts or eff_prompt, tw

    if not (eff_source or eff_facts):
        raise ValueError("Provide at least one of 'source_text', 'draft', 'facts', or 'prompt'.")

    eff_recipe = recipe_version
    if not eff_recipe:
        eff_recipe = V2_TRANSLATOR_RECIPE if is_v2_translator else "v1_legacy"

    audit_preview = eff_source or eff_facts or ""
    struct = infer_input_structure(
        audit_preview,
        requested_format=fmt,
        fallback_format=fallback_format,
        target_words=target_words,
    )
    eff_fmt = struct["format"]
    structure_hint = struct["structure_hint"]

    if eff_recipe == HUMAN_FAITHFUL_V3_RECIPE:
        audit_src = eff_source or eff_facts or ""
        choppy_notes = strip_prose_to_choppy_notes(audit_src)
        tw = struct["target_words"]
        built = build_prompt(
            facts=choppy_notes,
            voice=voice_description,
            target_words=tw,
            fmt=eff_fmt,
            context=context,
            glossary=glossary,
            structure_hint=structure_hint,
        )
        return built, "human_faithful_v3", audit_src, choppy_notes, tw

    if eff_recipe == V2_TRANSLATOR_RECIPE or is_v2_translator:
        if norm_mode == "translate":
            use_translate = True
        elif norm_mode in ("facts", "notes"):
            use_translate = False
        else:
            if eff_source:
                use_translate = True
            else:
                use_translate = not _looks_like_bullet_list(eff_facts or "")

        if use_translate:
            src_body = eff_source or eff_facts or ""
            tw = int(target_words) if (target_words and int(target_words) > 0) else max(4, len(src_body.split()))
            built = build_translate_prompt(
                source_draft=src_body,
                voice=voice_description,
                target_words=tw,
                fmt=eff_fmt,
                context=context,
                glossary=glossary,
                structure_hint=structure_hint,
            )
            return built, "translate", src_body, src_body, tw

        facts_body = eff_facts or eff_source or ""
        tw = (
            int(target_words)
            if (target_words and int(target_words) > 0)
            else max(12 if struct["is_short_copy"] else 40, int(round(len(facts_body.split()) * 1.25)))
        )
        built = build_telegraphic_prompt(
            facts=facts_body,
            voice=voice_description,
            target_words=tw,
            fmt=eff_fmt,
            context=context,
            glossary=glossary,
            structure_hint=structure_hint,
        )
        audit_src = eff_source or facts_body
        return built, "facts", audit_src, facts_body, tw

    # Legacy v1 sparse-note adapter fallback
    facts_body = eff_facts or eff_source or ""
    tw = int(target_words) if (target_words and int(target_words) > 0) else (
        max(4, len(eff_source.split())) if eff_source else 140
    )
    built = build_prompt(
        facts=facts_body,
        voice=voice_description,
        target_words=tw,
        fmt=eff_fmt,
        context=context,
        glossary=glossary,
        structure_hint=structure_hint,
    )
    audit_src = eff_source or facts_body
    return built, "legacy_v1", audit_src, facts_body, tw


def is_warm_inference() -> bool:
    return os.environ.get("WARM_INFERENCE", "false").strip().lower() in ("1", "true", "yes")


def get_auto_stop_interval() -> int:
    if is_warm_inference():
        return 0
    raw = os.environ.get("DAYTONA_AUTO_STOP_INTERVAL", "5").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 5


def get_sandbox_id() -> str:
    return (
        os.environ.get("DAYTONA_SANDBOX_ID")
        or os.environ.get("HOSTNAME")
        or "local-sandbox"
    ).strip()


# ==============================================================================
# 1. CLOUDFLARE R2 -> LOCAL SSD ADAPTER CACHE
# ==============================================================================

def _make_r2_client() -> tuple[Any, str]:
    import boto3
    from botocore.config import Config

    acct = os.environ.get("R2_ACCOUNT_ID", "").strip()
    bucket = (os.environ.get("R2_BUCKET") or DEFAULT_R2_BUCKET).strip()
    ak = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    sk = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    if not (acct and bucket and ak and sk):
        raise RuntimeError(
            "Missing R2 credentials (R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET)."
        )
    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{acct}.r2.cloudflarestorage.com",
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
        region_name="auto",
        config=Config(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}),
    )
    return s3, bucket


def _safe_extract_tar(raw_bytes: bytes, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            target = (dest_dir / Path(member.name).name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                continue
            extracted = tf.extractfile(member)
            if extracted is not None:
                target.write_bytes(extracted.read())


def _safe_extract_zip(raw_bytes: bytes, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (dest_dir / Path(info.filename).name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                continue
            target.write_bytes(zf.read(info))


def download_adapter_to_ssd(
    voice_id: str,
    adapter_key: str,
    *,
    adapter_url: str | None = None,
    cache_root: Path | None = None,
) -> tuple[Path, float]:
    """Download & unpack a LoRA adapter from R2 (or signed URL) to local SSD cache."""
    root = cache_root or LOCAL_ADAPTER_CACHE
    safe_vid = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in voice_id)[:64] or "voice"
    cache_id = adapter_key or adapter_url or "default"
    key_hash = hashlib.sha256(cache_id.encode("utf-8")).hexdigest()[:12]
    target_dir = root / safe_vid / key_hash

    if (target_dir / "adapter_config.json").is_file() and (target_dir / "adapter_model.safetensors").is_file():
        return target_dir, 0.0

    # Local path passthrough (handy for local smoke testing)
    if adapter_key and Path(adapter_key).is_dir() and (Path(adapter_key) / "adapter_config.json").is_file():
        return Path(adapter_key), 0.0

    t0 = time.perf_counter()
    staging = root / safe_vid / f".tmp_{key_hash}_{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        if adapter_url:
            req = urllib.request.Request(adapter_url, headers={"User-Agent": "prosode-daytona-infer/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            if adapter_url.lower().endswith(".zip") or raw[:2] == b"PK":
                _safe_extract_zip(raw, staging)
            else:
                _safe_extract_tar(raw, staging)
        else:
            s3, bucket = _make_r2_client()
            key = adapter_key.lstrip("/")
            if key.endswith(".tar.gz") or key.endswith(".tgz"):
                raw = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
                _safe_extract_tar(raw, staging)
            elif key.endswith(".zip"):
                raw = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
                _safe_extract_zip(raw, staging)
            else:
                prefix = key.rstrip("/")
                for fname in ("adapter_config.json", "adapter_model.safetensors", "prosode_meta.json"):
                    try:
                        raw = s3.get_object(Bucket=bucket, Key=f"{prefix}/{fname}")["Body"].read()
                        (staging / fname).write_bytes(raw)
                    except Exception:
                        if fname != "prosode_meta.json":
                            raise

        if not (staging / "adapter_config.json").is_file() or not (staging / "adapter_model.safetensors").is_file():
            raise RuntimeError(
                f"Adapter '{cache_id}' missing required adapter_config.json or adapter_model.safetensors."
            )

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(target_dir))
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return target_dir, load_ms


# ==============================================================================
# 2. MULTI-LORA INFERENCE ENGINE (vLLM PRIMARY + TRANSFORMERS/PEFT FALLBACK)
# ==============================================================================

class DaytonaInferenceEngine:
    """Multi-LoRA GPU inference engine enforcing Law 1, Law 4 (damp=0.0), 32k context & K=2 guards."""

    def __init__(self, base_model: str | None = None, preferred_backend: str | None = None) -> None:
        self.base_model = validate_pure_base_model(
            base_model or os.environ.get("PROSODE_BASE_MODEL", DEFAULT_BASE_MODEL)
        )
        self.preferred_backend = (
            preferred_backend or os.environ.get("PROSODE_INFER_BACKEND", "auto")
        ).strip().lower()
        self.backend: str = "uninitialized"
        self.tokenizer: Any = None
        self.vllm_engine: Any = None
        self.hf_model: Any = None
        self.logit_bias: dict[int, float] = {}
        self.logits_processor: Any = None
        self._init_lock = asyncio.Lock()
        self._load_task: asyncio.Task[None] | None = None
        self._adapter_locks: dict[str, asyncio.Lock] = {}
        self._lora_id_map: dict[str, int] = {}
        self._loaded_peft_adapters: set[str] = set()
        self._served_requests = 0
        self._startup_ms: float | None = None
        # llama.cpp backend: a running llama-server with the 4-bit base model and voices as GGUF LoRAs
        self.llamacpp_url = os.environ.get("PROSODE_LLAMACPP_URL", "http://127.0.0.1:8080").rstrip("/")
        self._llamacpp_lora_ids: dict[str, int] = {}
        # Lightweight GPU-batched NLI Semantic Faithfulness Reranker (~288MB VRAM, ~10-20ms)
        self.enable_nli_guard = (
            os.environ.get("PROSODE_ENABLE_NLI_GUARD", "true").strip().lower() not in ("0", "false", "no")
        )
        self.nli_model_id = (os.environ.get("PROSODE_NLI_MODEL") or DEFAULT_NLI_MODEL).strip()
        self.nli_tokenizer: Any = None
        self.nli_model: Any = None
        self._nli_label_map: tuple[int, int, int] = (0, 1, 2)  # (contradiction, entailment, neutral)
        self._nli_lock = asyncio.Lock()
        self._nli_task: asyncio.Task[None] | None = None
        self._nli_failed = False

    @property
    def ready(self) -> bool:
        return self.backend in ("vllm", "transformers", "llamacpp")

    @property
    def nli_ready(self) -> bool:
        return self.nli_model is not None and self.nli_tokenizer is not None

    def trigger_background_load(self) -> None:
        """Start loading model weights asynchronously without blocking the caller."""
        if self.ready:
            self.trigger_nli_background_load()
            return
        if self._load_task is None or self._load_task.done():
            self._load_task = asyncio.create_task(self.ensure_loaded())

    def trigger_nli_background_load(self) -> None:
        """Start loading the lightweight NLI judge in the background after the base model is ready."""
        if not self.enable_nli_guard or self.nli_ready or self._nli_failed:
            return
        if self._nli_task is None or self._nli_task.done():
            try:
                self._nli_task = asyncio.create_task(self._ensure_nli_loaded())
            except RuntimeError:
                pass

    def _get_lora_int_id(self, adapter_key: str) -> int:
        if adapter_key not in self._lora_id_map:
            digest = int(hashlib.sha256(adapter_key.encode("utf-8")).hexdigest()[:8], 16)
            self._lora_id_map[adapter_key] = max(1, digest & 0x7FFFFFFF)
        return self._lora_id_map[adapter_key]

    async def ensure_loaded(self) -> None:
        if self.ready:
            self.trigger_nli_background_load()
            return
        async with self._init_lock:
            if self.ready:
                self.trigger_nli_background_load()
                return
            await asyncio.to_thread(self._load_sync)
        self.trigger_nli_background_load()

    async def _ensure_nli_loaded(self) -> None:
        if not self.enable_nli_guard or self.nli_ready or self._nli_failed:
            return
        async with self._nli_lock:
            if self.nli_ready or self._nli_failed:
                return
            await asyncio.to_thread(self._load_nli_sync)

    def _load_nli_sync(self) -> None:
        """Load the lightweight NLI faithfulness judge (~288MB fp16) with graceful fallback."""
        if not self.enable_nli_guard or self.nli_ready or self._nli_failed:
            return
        try:
            import torch
            import torch.nn.functional as F
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            allow_cpu = os.environ.get("PROSODE_NLI_ALLOW_CPU", "false").strip().lower() in ("1", "true", "yes")
            use_cuda = torch.cuda.is_available()
            if not use_cuda and not allow_cpu:
                self._nli_failed = True
                return

            t0 = time.perf_counter()
            tok = AutoTokenizer.from_pretrained(self.nli_model_id)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                self.nli_model_id,
                dtype=(torch.float16 if use_cuda else torch.float32),
            )
            device = "cuda" if use_cuda else "cpu"
            mdl = mdl.to(device).eval()

            id2label = {int(k): str(v).lower() for k, v in getattr(mdl.config, "id2label", {}).items()}
            con_idx = next((i for i, lbl in id2label.items() if "contra" in lbl), 0)
            ent_idx = next((i for i, lbl in id2label.items() if "entail" in lbl), 1)
            neu_idx = next((i for i, lbl in id2label.items() if "neut" in lbl), 2)

            # Warm up 1 tiny pair so first real request runs at steady-state ~10-20ms
            enc = tok(["A"], ["A"], return_tensors="pt", truncation=True, max_length=64).to(device)
            with torch.no_grad():
                _ = F.softmax(mdl(**enc).logits.float(), dim=-1)

            self.nli_tokenizer = tok
            self.nli_model = mdl
            self._nli_label_map = (con_idx, ent_idx, neu_idx)
            load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            print(
                f"[{SERVICE_NAME}] NLI guard ready model={self.nli_model_id} device={device} "
                f"labels={id2label} load_ms={load_ms}",
                flush=True,
            )
        except Exception as exc:
            self._nli_failed = True
            print(f"[{SERVICE_NAME}] NLI guard unavailable ({exc}); continuing without NLI reranker.", flush=True)

    def _score_candidates_nli_sync(
        self,
        *,
        source_text: str,
        candidates: list[str],
        glossary: dict[str, str] | list[str] | str | None = None,
    ) -> list[dict[str, float]] | None:
        """Score all K candidates in 1 GPU-batched forward pass against source_text (+ glossary)."""
        if not self.nli_ready or not candidates or not (source_text or "").strip():
            return None
        try:
            import torch
            import torch.nn.functional as F

            premise = (source_text or "").strip()
            glossary_txt = format_glossary_block(glossary) if glossary else ""
            if glossary_txt:
                premise = f"{premise}\n{glossary_txt}"

            pairs: list[tuple[str, str]] = []
            # Per candidate: (sent_start_idx, sent_count, full_pair_idx_or_None)
            slices: list[tuple[int, int, int | None]] = []
            for raw in candidates:
                cleaned = clean_generated_text(raw, source_text=source_text, single_paragraph=False).strip()
                if not cleaned:
                    slices.append((len(pairs), 0, None))
                    continue
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
                if not sents:
                    sents = [cleaned]
                # Cap sentences per candidate so a single batch stays < ~54 pairs (~20-35ms)
                sents = sents[:8]
                s_start = len(pairs)
                for s in sents:
                    pairs.append((premise, s))
                full_idx: int | None = None
                if len(sents) > 1:
                    full_idx = len(pairs)
                    pairs.append((premise, cleaned))
                slices.append((s_start, len(sents), full_idx))

            if not pairs:
                return None

            device = next(self.nli_model.parameters()).device
            con_idx, ent_idx, _ = self._nli_label_map
            enc = self.nli_tokenizer(
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            with torch.no_grad():
                probs = F.softmax(self.nli_model(**enc).logits.float(), dim=-1).cpu().tolist()
            del enc

            out_scores: list[dict[str, float]] = []
            for s_start, s_count, full_idx in slices:
                if s_count == 0:
                    out_scores.append({"contradiction_max": 0.0, "entailment_mean": 0.0, "unsupported_frac": 1.0})
                    continue
                sent_probs = probs[s_start : s_start + s_count]
                c_max = max(p[con_idx] for p in sent_probs)
                if full_idx is not None:
                    c_max = max(c_max, probs[full_idx][con_idx])
                e_mean = sum(p[ent_idx] for p in sent_probs) / s_count
                unsup = sum(1 for p in sent_probs if p[ent_idx] < 0.45) / s_count
                out_scores.append({
                    "contradiction_max": round(float(c_max), 4),
                    "entailment_mean": round(float(e_mean), 4),
                    "unsupported_frac": round(float(unsup), 4),
                })
            return out_scores
        except Exception as exc:
            print(f"[{SERVICE_NAME}] NLI scoring skipped: {exc}", flush=True)
            return None

    async def _score_candidates_nli(
        self,
        *,
        source_text: str,
        candidates: list[str],
        glossary: dict[str, str] | list[str] | str | None = None,
    ) -> list[dict[str, float]] | None:
        if not self.enable_nli_guard or self._nli_failed or len(candidates) < 2:
            return None
        if not self.nli_ready:
            self.trigger_nli_background_load()
            if self._nli_task is not None and not self._nli_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(self._nli_task), timeout=8.0)
                except Exception:
                    return None
        if not self.nli_ready:
            return None
        return await asyncio.to_thread(
            self._score_candidates_nli_sync,
            source_text=source_text,
            candidates=candidates,
            glossary=glossary,
        )

    def _load_sync(self) -> None:
        # Container-safe shims (httpx2/brotli & disable Triton kernelize without gcc)
        try:
            import brotli
            import httpx2._decoders as _h2d

            try:
                brotli.Decompressor().process(b"", output_buffer_limit=1)
            except TypeError:
                _orig_init = _h2d.BrotliDecoder.__init__

                def _compat_init(s: Any) -> None:
                    _orig_init(s)
                    _orig_fn = s._decompress
                    s._decompress = lambda data, output_buffer_limit=None, _f=_orig_fn: _f(data)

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

            _mu.PreTrainedModel.set_use_kernels = lambda s, *a, **kw: None  # type: ignore[method-assign]
        except Exception:
            pass

        from transformers import AutoTokenizer

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Ban ONLY punctuation (em-dashes, en-dashes, '--', curly quotes) at decode time.
        # Never mid-decode ban English words (which creates syntax holes like 'to into');
        # slop lexicon & frames are filtered cleanly via input pre-cleaning + K-candidate ranking.
        self.logit_bias = build_vllm_logit_bias(
            self.tokenizer,
            penalty=-100.0,
            ban_curly_quotes=True,
            ban_tier1_words=False,
        )
        self.logits_processor = ZeroTellLogitsProcessor(
            self.tokenizer,
            ban_curly_quotes=True,
            ban_tier1_words=False,
            damp_strength=0.0,  # Law 4: NO AntiPeak distortion
        )

        if self.preferred_backend == "llamacpp":
            self._refresh_llamacpp_loras_sync(wait_s=120.0)
            self.backend = "llamacpp"
            self._startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            print(
                f"[{SERVICE_NAME}] llama.cpp ready url={self.llamacpp_url} "
                f"voices={sorted(self._llamacpp_lora_ids)} banned_tokens={len(self.logit_bias)}",
                flush=True,
            )
            return

        use_vllm = self.preferred_backend in ("auto", "vllm")
        if use_vllm:
            try:
                # Container-safe defaults (no nvcc/deep_gemm needed in runtime Docker images)
                os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
                os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
                os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

                from vllm import AsyncEngineArgs, AsyncLLMEngine

                arg_fields = {f.name for f in dataclasses.fields(AsyncEngineArgs)}
                enforce_eager = os.environ.get("VLLM_ENFORCE_EAGER", "false").strip().lower() in (
                    "1", "true", "yes"
                )
                engine_kwargs: dict[str, Any] = {
                    "model": self.base_model,
                    "dtype": "bfloat16",
                    "enable_lora": True,
                    "max_lora_rank": 32,
                    "max_loras": 16,
                    "max_model_len": MAX_MODEL_LEN,
                    "enable_prefix_caching": True,
                    "trust_remote_code": True,
                    "gpu_memory_utilization": float(os.environ.get("VLLM_GPU_MEM_UTIL", "0.84")),
                }
                if "max_num_seqs" in arg_fields:
                    engine_kwargs["max_num_seqs"] = int(os.environ.get("VLLM_MAX_NUM_SEQS", "32"))
                if "language_model_only" in arg_fields:
                    engine_kwargs["language_model_only"] = True
                if "gdn_prefill_backend" in arg_fields:
                    engine_kwargs["gdn_prefill_backend"] = os.environ.get("VLLM_GDN_PREFILL_BACKEND", "triton")
                if enforce_eager:
                    engine_kwargs["enforce_eager"] = True
                elif "compilation_config" in arg_fields:
                    # Skip slow 37s inductor compile (mode=0) while capturing FULL decode CUDA graphs
                    # for small K=1..16 batches -> 1.8s (60w) / 4.9s (200w) warm K=6 latency!
                    try:
                        from vllm.config import CompilationConfig, CUDAGraphMode

                        engine_kwargs["compilation_config"] = CompilationConfig(
                            mode=0,
                            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                            cudagraph_capture_sizes=[1, 2, 4, 6, 8, 12, 16],
                        )
                    except Exception:
                        engine_kwargs["enforce_eager"] = False

                engine_args = AsyncEngineArgs(**engine_kwargs)
                self.vllm_engine = AsyncLLMEngine.from_engine_args(engine_args)
                self.backend = "vllm"
                self._startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                print(
                    f"[{SERVICE_NAME}] vLLM ready model={self.base_model} max_model_len={MAX_MODEL_LEN} "
                    f"enforce_eager={enforce_eager} banned_tokens={len(self.logit_bias)} startup_ms={self._startup_ms}",
                    flush=True,
                )
                return
            except Exception as exc:
                if self.preferred_backend == "vllm":
                    raise
                print(f"[{SERVICE_NAME}] vLLM unavailable ({exc}); falling back to transformers+PEFT.", flush=True)

        # Fallback: transformers + PEFT
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

        cfg = AutoConfig.from_pretrained(self.base_model, trust_remote_code=True)
        archs = getattr(cfg, "architectures", None) or []
        is_mm = any("ConditionalGeneration" in a or "ImageTextToText" in a for a in archs)
        cls = AutoModelForImageTextToText if is_mm else AutoModelForCausalLM
        self.hf_model = cls.from_pretrained(
            self.base_model,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        ).eval()
        self.backend = "transformers"
        self._startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        print(
            f"[{SERVICE_NAME}] transformers+PEFT ready model={self.base_model} startup_ms={self._startup_ms}",
            flush=True,
        )

    async def _prepare_adapter(
        self, voice_id: str, adapter_key: str | None, adapter_url: str | None = None
    ) -> tuple[Path | None, float]:
        if not (adapter_key or adapter_url):
            return None, 0.0
        cache_key = adapter_key or adapter_url or voice_id
        lock = self._adapter_locks.setdefault(cache_key, asyncio.Lock())
        async with lock:
            return await asyncio.to_thread(
                download_adapter_to_ssd,
                voice_id,
                adapter_key or "",
                adapter_url=adapter_url,
            )

    def _build_vllm_sampling_params(
        self,
        *,
        max_tokens: int,
        temperature: float,
        min_p: float,
        repetition_penalty: float,
        num_candidates: int,
        stop_sequences: list[str] | None = None,
    ) -> Any:
        from vllm import SamplingParams

        kwargs: dict[str, Any] = {
            "n": num_candidates,
            "temperature": temperature,
            "min_p": min_p,
            "repetition_penalty": repetition_penalty,
            "max_tokens": max_tokens,
        }
        sig = inspect.signature(SamplingParams.__init__)
        if "stop" in sig.parameters and stop_sequences:
            kwargs["stop"] = list(stop_sequences)
        if "bad_words" in sig.parameters:
            kwargs["bad_words"] = ZERO_TELL_PUNCT_BAD_WORDS
        if "logit_bias" in sig.parameters and self.logit_bias:
            kwargs["logit_bias"] = self.logit_bias
        if "logprobs" in sig.parameters:
            kwargs["logprobs"] = 0  # Populates cumulative_logprob for human-zone PPL scoring
        return SamplingParams(**kwargs)

    def _score_candidates_base_curvature_sync(self, candidates: list[str]) -> list[dict[str, float]] | None:
        """Compute exact Fast-DetectGPT conditional curvature + PPL under the already-loaded pure base model.

        Runs 1 single batched forward pass with LoRA temporarily disabled (~80ms on L40S/H100, 0 extra VRAM,
        100% domain-agnostic with zero hardcoded phrase lists).
        """
        if self.hf_model is None or self.tokenizer is None or not candidates:
            return None
        import torch
        import torch.nn.functional as F
        from peft import PeftModel

        device = next(self.hf_model.parameters()).device
        is_peft = isinstance(self.hf_model, PeftModel)
        prev_side = getattr(self.tokenizer, "padding_side", "left")
        self.tokenizer.padding_side = "right"
        cleaned = [(c or "").strip() or " " for c in candidates]
        scores: list[dict[str, float]] = []

        try:
            if is_peft:
                self.hf_model.disable_adapter_layers()
            enc = self.tokenizer(
                cleaned,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            input_ids = enc["input_ids"]
            attn = enc["attention_mask"]

            with torch.no_grad():
                logits = self.hf_model(input_ids=input_ids, attention_mask=attn).logits[:, :-1, :].float()

            target_ids = input_ids[:, 1:]
            valid_mask = attn[:, 1:].float()
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            chosen_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

            mu = (probs * log_probs).sum(dim=-1)
            var = torch.clamp((probs * (log_probs ** 2)).sum(dim=-1) - (mu ** 2), min=1e-6)

            for i in range(len(candidates)):
                m = valid_mask[i]
                n_tok = float(m.sum().item())
                if n_tok < 8:
                    scores.append({"base_z": 0.0, "base_ppl": 0.0})
                    continue
                diff_sum = float(((chosen_lp[i] - mu[i]) * m).sum().item())
                var_sum = float((var[i] * m).sum().item())
                bz = diff_sum / math.sqrt(max(var_sum, 1e-6))
                nll = float(((-chosen_lp[i]) * m).sum().item()) / n_tok
                bppl = math.exp(min(nll, 20.0))
                scores.append({"base_z": round(bz, 3), "base_ppl": round(bppl, 2)})
            del enc, logits, log_probs, probs
        except Exception as exc:
            print(f"[{SERVICE_NAME}] base curvature scoring skipped: {exc}", flush=True)
            return None
        finally:
            self.tokenizer.padding_side = prev_side
            if is_peft:
                self.hf_model.enable_adapter_layers()
        return scores

    def _generate_transformers_sync(
        self,
        *,
        prompt: str,
        adapter_dir: Path | None,
        adapter_name: str,
        max_tokens: int,
        temperature: float,
        min_p: float,
        repetition_penalty: float,
        num_candidates: int,
    ) -> tuple[list[str], int, int, list[dict[str, float]] | None]:
        import torch
        from peft import PeftModel
        from transformers import LogitsProcessorList

        if adapter_dir is not None:
            if not isinstance(self.hf_model, PeftModel):
                self.hf_model = PeftModel.from_pretrained(self.hf_model, str(adapter_dir), adapter_name=adapter_name)
                self._loaded_peft_adapters.add(adapter_name)
            else:
                if adapter_name not in self._loaded_peft_adapters:
                    self.hf_model.load_adapter(str(adapter_dir), adapter_name=adapter_name)
                    self._loaded_peft_adapters.add(adapter_name)
                self.hf_model.set_adapter(adapter_name)
        elif isinstance(self.hf_model, PeftModel):
            self.hf_model.disable_adapter_layers()

        device = next(self.hf_model.parameters()).device
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_MODEL_LEN).to(device)
        in_len = int(enc["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
            "num_return_sequences": num_candidates,
            "repetition_penalty": repetition_penalty,
            "logits_processor": LogitsProcessorList([self.logits_processor]),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["min_p"] = min_p

        try:
            with torch.no_grad():
                out = self.hf_model.generate(**enc, **gen_kwargs)
        finally:
            if adapter_dir is None and isinstance(self.hf_model, PeftModel):
                self.hf_model.enable_adapter_layers()

        candidates: list[str] = []
        completion_tokens = 0
        for row in out:
            gen_ids = row[in_len:]
            completion_tokens += int(gen_ids.shape[0])
            candidates.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True))

        curv_scores = (
            self._score_candidates_base_curvature_sync(candidates)
            if len(candidates) >= 2
            else None
        )
        return candidates, in_len, completion_tokens, curv_scores

    def _refresh_llamacpp_loras_sync(self, wait_s: float = 0.0) -> None:
        """Map voice folder names to llama-server LoRA ids (started with --lora <voice>/adapter.gguf)."""
        import httpx

        deadline = time.monotonic() + wait_s
        while True:
            try:
                if httpx.get(f"{self.llamacpp_url}/health", timeout=5.0).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError(f"llama-server is not reachable at {self.llamacpp_url}")
            time.sleep(2.0)
        adapters = httpx.get(f"{self.llamacpp_url}/lora-adapters", timeout=10.0).json()
        ids: dict[str, int] = {}
        for a in adapters:
            parts = str(a.get("path") or "").replace("\\", "/").rsplit("/", 2)
            if len(parts) >= 2:
                ids[parts[-2]] = int(a["id"])
        self._llamacpp_lora_ids = ids

    def _llamacpp_lora_id(self, adapter_dir: Path) -> int:
        name = Path(adapter_dir).name
        if name not in self._llamacpp_lora_ids:
            self._refresh_llamacpp_loras_sync()
        if name not in self._llamacpp_lora_ids:
            raise RuntimeError(
                f"Voice '{name}' is not loaded in llama-server. Convert it to {name}/adapter.gguf "
                "and restart llama-server so it loads the new adapter."
            )
        return self._llamacpp_lora_ids[name]

    async def _generate_llamacpp(
        self,
        *,
        prompt: str,
        adapter_dir: Path | None,
        max_tokens: int,
        temperature: float,
        min_p: float,
        repetition_penalty: float,
        num_candidates: int,
        stop_seqs: list[str] | None,
    ) -> tuple[list[str], int, int, list[float] | None]:
        import httpx

        chosen = await asyncio.to_thread(self._llamacpp_lora_id, adapter_dir) if adapter_dir is not None else None
        # Name every loaded voice: llama-server applies all of them at full scale when the list is empty
        lora = [{"id": i, "scale": 1.0 if i == chosen else 0.0} for i in sorted(set(self._llamacpp_lora_ids.values()))]
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "min_p": min_p,
            # Same order as the transformers path: penalty over the whole sequence, then temperature, then min_p
            "repeat_penalty": repetition_penalty,
            "repeat_last_n": 32768,  # whole sequence; llama-server rejects -1
            "samplers": ["penalties", "temperature", "min_p"],
            "logit_bias": [[tid, bias] for tid, bias in self.logit_bias.items()],
            "stop": list(stop_seqs or []),
            "n_probs": 1,
            "cache_prompt": True,
            "lora": lora,
        }
        async with httpx.AsyncClient(timeout=600.0) as client:

            async def one_candidate() -> dict[str, Any]:
                seed = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
                resp = await client.post(f"{self.llamacpp_url}/completion", json={**payload, "seed": seed})
                resp.raise_for_status()
                return resp.json()

            results = await asyncio.gather(*(one_candidate() for _ in range(num_candidates)))

        candidates = [str(r.get("content") or "") for r in results]
        ppls: list[float] = []
        for r in results:
            lps = [float(p["logprob"]) for p in (r.get("completion_probabilities") or []) if "logprob" in p]
            ppls.append(math.exp(min(20.0, max(-20.0, -sum(lps) / len(lps)))) if len(lps) >= 10 else 0.0)
        prompt_tokens = int(results[0].get("tokens_evaluated") or 0) if results else 0
        completion_tokens = sum(int(r.get("tokens_predicted") or 0) for r in results)
        return candidates, prompt_tokens, completion_tokens, (ppls if any(p > 0 for p in ppls) else None)

    async def _run_raw_generation(
        self,
        *,
        safe_prompt: str,
        budget_info: dict[str, Any],
        voice_id: str,
        adapter_dir: Path | None,
        adapter_key: str | None,
        adapter_url: str | None,
        eff_max_tokens: int,
        temperature: float,
        min_p: float,
        repetition_penalty: float,
        num_candidates: int,
        stop_seqs: list[str] | None,
    ) -> tuple[list[str], int, int, list[float] | None, list[dict[str, float]] | None]:
        k = max(1, min(int(num_candidates), 12))
        cand_ppls: list[float] | None = None
        cand_logit_scores: list[dict[str, float]] | None = None

        if self.backend == "vllm":
            from vllm.lora.request import LoRARequest

            lora_req = None
            if adapter_dir is not None:
                cache_key = adapter_key or adapter_url or voice_id
                lora_req = LoRARequest(
                    lora_name=f"{voice_id}:{cache_key[-24:]}",
                    lora_int_id=self._get_lora_int_id(cache_key),
                    lora_path=str(adapter_dir),
                )
            sampling_params = self._build_vllm_sampling_params(
                max_tokens=eff_max_tokens,
                temperature=temperature,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                num_candidates=k,
                stop_sequences=stop_seqs,
            )
            req_id = f"prosode_{uuid.uuid4().hex}"
            final_output = None
            async for req_output in self.vllm_engine.generate(
                safe_prompt,
                sampling_params,
                request_id=req_id,
                lora_request=lora_req,
            ):
                final_output = req_output

            if final_output is None or not final_output.outputs:
                raise RuntimeError("vLLM engine returned no completion outputs.")

            raw_candidates = [o.text for o in final_output.outputs]
            ppls_tmp: list[float] = []
            for o in final_output.outputs:
                cum_lp = getattr(o, "cumulative_logprob", None)
                tids = getattr(o, "token_ids", None) or []
                if isinstance(cum_lp, (int, float)) and len(tids) >= 10:
                    ppls_tmp.append(math.exp(min(20.0, max(-20.0, -float(cum_lp) / len(tids)))))
                else:
                    ppls_tmp.append(0.0)
            if any(p > 0 for p in ppls_tmp):
                cand_ppls = ppls_tmp
            prompt_tokens = len(getattr(final_output, "prompt_token_ids", None) or []) or budget_info["prompt_tokens_est"]
            completion_tokens = sum(len(getattr(o, "token_ids", None) or []) for o in final_output.outputs)
        elif self.backend == "llamacpp":
            raw_candidates, prompt_tokens, completion_tokens, cand_ppls = await self._generate_llamacpp(
                prompt=safe_prompt,
                adapter_dir=adapter_dir,
                max_tokens=eff_max_tokens,
                temperature=temperature,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                num_candidates=k,
                stop_seqs=stop_seqs,
            )
            prompt_tokens = prompt_tokens or budget_info["prompt_tokens_est"]
        else:
            adapter_name = f"adp_{self._get_lora_int_id(adapter_key or adapter_url or voice_id)}"
            raw_candidates, prompt_tokens, completion_tokens, cand_logit_scores = await asyncio.to_thread(
                self._generate_transformers_sync,
                prompt=safe_prompt,
                adapter_dir=adapter_dir,
                adapter_name=adapter_name,
                max_tokens=eff_max_tokens,
                temperature=temperature,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                num_candidates=k,
            )

        return raw_candidates, int(prompt_tokens), int(completion_tokens), cand_ppls, cand_logit_scores

    @staticmethod
    def _needs_quality_retry(selected: dict[str, Any]) -> bool:
        """Trigger 1 fast automatic retry batch when batch 1 has low anchor recall, NLI contradiction, hallucination, or clipping."""
        fa = selected.get("faithfulness") or {}
        guards = selected.get("guards") or {}
        if float(fa.get("anchor_recall", 1.0)) < 0.75:
            return True
        nli_c = guards.get("nli_contradiction")
        if isinstance(nli_c, (int, float)) and float(nli_c) >= 0.45:
            return True
        if len(fa.get("hallucinated_tokens") or []) > 0:
            return True
        if bool(guards.get("clipped_ending")):
            return True
        return False

    async def infer(
        self,
        *,
        voice_id: str = "default",
        adapter_key: str | None = None,
        adapter_url: str | None = None,
        source_text: str | None = None,
        draft: str | None = None,
        mode: str = "auto",
        facts: str | None = None,
        prompt: str | None = None,
        voice_description: str = VOICE_PRE2022,
        fmt: str = "auto",
        voice_context_type: str = "post",
        target_words: int | None = None,
        max_chars: int | None = None,
        context: str | None = None,
        glossary: dict[str, str] | list[str] | str | None = None,
        max_tokens: int = 512,
        temperature: float = DEFAULT_DECODE_CONFIG["temperature"],
        min_p: float = DEFAULT_DECODE_CONFIG["min_p"],
        repetition_penalty: float = DEFAULT_DECODE_CONFIG["repetition_penalty"],
        num_candidates: int = DEFAULT_DECODE_CONFIG["num_candidates"],
        truncate_context: bool = False,
        avoid_text: str | None = None,
        forbidden_terms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate K candidates with damp=0.0 + punctuation Zero-Tell ban and rank via v3 faithfulness + human-zone guard."""
        await self.ensure_loaded()
        is_cold = self._served_requests == 0
        self._served_requests += 1

        adapter_dir, adapter_load_ms = await self._prepare_adapter(voice_id, adapter_key, adapter_url)
        adapter_meta = read_adapter_meta(adapter_dir)
        detected_recipe = str(adapter_meta.get("recipe_version") or "").strip()
        effective_recipe = detected_recipe or (HUMAN_FAITHFUL_V3_RECIPE if adapter_dir is None else "v1_legacy")
        is_modern_faithful = effective_recipe in (HUMAN_FAITHFUL_V3_RECIPE, V2_TRANSLATOR_RECIPE)

        # If caller left the generic default voice description, honor the adapter's trained voice_description
        resolved_voice = voice_description
        if (
            adapter_dir is not None
            and resolved_voice == VOICE_PRE2022
            and isinstance(adapter_meta.get("voice_description"), str)
            and adapter_meta["voice_description"].strip()
        ):
            resolved_voice = adapter_meta["voice_description"].strip()

        fallback_fmt = str(voice_context_type or adapter_meta.get("context_type") or "post").strip() or "post"
        eff_source = (source_text or draft or "").strip() or None
        struct = infer_input_structure(
            eff_source or (facts or ""),
            requested_format=fmt,
            fallback_format=fallback_fmt,
            target_words=target_words,
        )
        built_prompt, resolved_mode, audit_source, facts_ref, resolved_tw = _resolve_prompt_and_mode(
            is_v2_translator=(effective_recipe == V2_TRANSLATOR_RECIPE),
            recipe_version=effective_recipe,
            mode=mode,
            source_text=eff_source,
            facts=facts,
            prompt=prompt,
            voice_description=resolved_voice,
            target_words=target_words,
            fmt=fmt,
            context=context,
            glossary=glossary,
            fallback_format=fallback_fmt,
        )

        eff_max_tokens = max_tokens
        stop_seqs: list[str] | None = None
        if resolved_mode in ("human_faithful_v3", "translate", "translate_telegraphic") and audit_source:
            eff_max_tokens = compute_translation_max_tokens(
                audit_source,
                requested_max_tokens=max_tokens,
                target_words=resolved_tw if resolved_mode == "human_faithful_v3" else target_words,
            )
            stop_seqs = list(TRANSLATION_STOP_SEQUENCES)

        # Always guarantee >=120 tokens headroom (2.4x target_words + 24) so vLLM NEVER hard-clips mid-sentence!
        eff_max_tokens = max(eff_max_tokens, 120, min(4096, int(resolved_tw * 2.4 + 24)))
        if struct["is_short_copy"]:
            base_stops = list(stop_seqs or TRANSLATION_STOP_SEQUENCES)
            if "\n\n" not in base_stops:
                base_stops.append("\n\n")
            stop_seqs = base_stops

        eff_num_candidates = int(num_candidates)
        if self.backend not in ("vllm", "llamacpp") and resolved_tw >= 140:
            eff_num_candidates = min(eff_num_candidates, 4)

        safe_prompt, budget_info = enforce_context_budget(
            built_prompt,
            max_model_len=MAX_MODEL_LEN,
            max_new_tokens=eff_max_tokens,
            tokenizer=self.tokenizer,
            truncate_context=truncate_context,
        )

        raw_candidates, prompt_tokens, completion_tokens, cand_ppls, cand_logit_scores = await self._run_raw_generation(
            safe_prompt=safe_prompt,
            budget_info=budget_info,
            voice_id=voice_id,
            adapter_dir=adapter_dir,
            adapter_key=adapter_key,
            adapter_url=adapter_url,
            eff_max_tokens=eff_max_tokens,
            temperature=temperature,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            num_candidates=eff_num_candidates,
            stop_seqs=stop_seqs,
        )

        retry_used = False
        if is_modern_faithful and (eff_source or (facts and facts.strip())):
            sel_tw = (
                resolved_tw
                if (resolved_mode not in ("translate", "human_faithful_v3") or target_words or struct["is_short_copy"])
                else None
            )
            cand_nli_scores = await self._score_candidates_nli(
                source_text=audit_source,
                candidates=raw_candidates,
                glossary=glossary,
            )
            selected = select_best_translation_candidate(
                raw_candidates,
                source_text=audit_source,
                target_words=sel_tw,
                max_chars=max_chars,
                logit_scores=cand_logit_scores,
                cand_ppls=cand_ppls,
                nli_scores=cand_nli_scores,
                glossary=glossary,
                is_short_copy=struct["is_short_copy"],
                single_paragraph=struct["is_short_copy"],
                avoid_text=avoid_text,
                forbidden_terms=forbidden_terms,
                fmt=struct["format"],
            )
            # Automatic 1-batch rescue if best candidate still failed anchor recall, NLI, hallucination, or clipping
            if self._needs_quality_retry(selected):
                retry_used = True
                retry_notes = ensure_anchors_in_notes(audit_source, strip_prose_to_choppy_notes(audit_source))
                retry_hint = (
                    f"{struct['structure_hint']} Include every exact name, number, and fact below verbatim. "
                    "Invent nothing."
                ).strip()
                retry_prompt = build_prompt(
                    facts=retry_notes,
                    voice=resolved_voice,
                    target_words=resolved_tw,
                    fmt=struct["format"],
                    context=context,
                    glossary=glossary,
                    structure_hint=retry_hint,
                )
                safe_retry_prompt, retry_budget = enforce_context_budget(
                    retry_prompt,
                    max_model_len=MAX_MODEL_LEN,
                    max_new_tokens=eff_max_tokens,
                    tokenizer=self.tokenizer,
                    truncate_context=truncate_context,
                )
                retry_k = max(eff_num_candidates, 6) if self.backend in ("vllm", "llamacpp") else eff_num_candidates
                r_cands, r_pt, r_ct, r_ppls, r_logits = await self._run_raw_generation(
                    safe_prompt=safe_retry_prompt,
                    budget_info=retry_budget,
                    voice_id=voice_id,
                    adapter_dir=adapter_dir,
                    adapter_key=adapter_key,
                    adapter_url=adapter_url,
                    eff_max_tokens=eff_max_tokens,
                    temperature=min(float(temperature), 0.55),
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    num_candidates=retry_k,
                    stop_seqs=stop_seqs,
                )
                prompt_tokens += r_pt
                completion_tokens += r_ct
                r_nli = await self._score_candidates_nli(
                    source_text=audit_source,
                    candidates=r_cands,
                    glossary=glossary,
                )
                all_cands = list(raw_candidates) + list(r_cands)
                all_ppls: list[float] | None = None
                if cand_ppls or r_ppls:
                    all_ppls = (list(cand_ppls) if cand_ppls else [0.0] * len(raw_candidates)) + (
                        list(r_ppls) if r_ppls else [0.0] * len(r_cands)
                    )
                all_logits: list[dict[str, float]] | None = None
                if cand_logit_scores or r_logits:
                    all_logits = (
                        list(cand_logit_scores) if cand_logit_scores else [{} for _ in raw_candidates]
                    ) + (list(r_logits) if r_logits else [{} for _ in r_cands])
                all_nli: list[dict[str, float]] | None = None
                if cand_nli_scores or r_nli:
                    all_nli = (
                        list(cand_nli_scores)
                        if cand_nli_scores
                        else [{"contradiction_max": 0.0, "entailment_mean": 1.0, "unsupported_frac": 0.0}] * len(raw_candidates)
                    ) + (
                        list(r_nli)
                        if r_nli
                        else [{"contradiction_max": 0.0, "entailment_mean": 1.0, "unsupported_frac": 0.0}] * len(r_cands)
                    )
                selected = select_best_translation_candidate(
                    all_cands,
                    source_text=audit_source,
                    target_words=sel_tw,
                    max_chars=max_chars,
                    logit_scores=all_logits,
                    cand_ppls=all_ppls,
                    nli_scores=all_nli,
                    glossary=glossary,
                    is_short_copy=struct["is_short_copy"],
                    single_paragraph=struct["is_short_copy"],
                    avoid_text=avoid_text,
                    forbidden_terms=forbidden_terms,
                    fmt=struct["format"],
                )
            faithfulness = selected["faithfulness"]
        else:
            source_ref = ((context or "") + "\n" + audit_source).strip()
            selected = select_best_candidate(
                raw_candidates,
                source_text=source_ref,
                facts=facts_ref,
                target_words=resolved_tw,
            )
            faithfulness = (
                _faithfulness_summary(
                    audit_faithfulness_1to1(eff_source or audit_source, selected["text"], glossary=glossary)
                )
                if (eff_source or (facts and facts.strip()))
                else None
            )

        total_tokens = int(prompt_tokens) + int(completion_tokens)
        guards_out = dict(selected["guards"])
        if retry_used:
            guards_out["quality_retry_used"] = True

        return {
            "text": selected["text"],
            "usage": {
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "total_tokens": total_tokens,
            },
            "model": self.base_model,
            "voice_id": voice_id,
            "adapter_key": adapter_key,
            "adapter_load_ms": adapter_load_ms,
            "recipe_version": effective_recipe,
            "mode": resolved_mode,
            "inferred_format": struct["format"],
            "sandbox_id": get_sandbox_id(),
            "cold_start": is_cold,
            "backend": self.backend,
            "guards": guards_out,
            "faithfulness": faithfulness,
        }

    async def revise(
        self,
        *,
        voice_id: str = "default",
        adapter_key: str | None = None,
        adapter_url: str | None = None,
        draft: str,
        source_text: str | None = None,
        mode: str | None = None,
        replacements: list[dict[str, Any]] | None = None,
        target_span: str | None = None,
        paragraph_index: int | None = None,
        replacement_facts: str | None = None,
        feedback: str | None = None,
        fix_facts: str | None = None,
        voice_description: str = VOICE_PRE2022,
        fmt: str = "auto",
        voice_context_type: str = "post",
        target_words: int | None = None,
        max_chars: int | None = None,
        context: str | None = None,
        glossary: dict[str, str] | list[str] | str | None = None,
        max_tokens: int = 512,
        temperature: float = DEFAULT_DECODE_CONFIG["temperature"],
        min_p: float = DEFAULT_DECODE_CONFIG["min_p"],
        repetition_penalty: float = DEFAULT_DECODE_CONFIG["repetition_penalty"],
        num_candidates: int = DEFAULT_DECODE_CONFIG["num_candidates"],
        truncate_context: bool = False,
    ) -> dict[str, Any]:
        """Agentic targeted revision without frontier-LLM rewrites.

        - Mode `atomic`: applies exact token/phrase `replacements` in-place (0 GPU tokens, preserves
          ~99% of pre-RLHF LoRA tokens untouched).
        - Mode `reroll_span`: locates `target_span` or `paragraph_index` and re-generates ONLY that
          passage with the user's pre-RLHF voice LoRA using ONLY positive `replacement_facts`
          (or `fix_facts` alias; NEVER passes raw editing `feedback` to the base model).
        - Mode `reroll_full`: re-generates the entire draft with the voice LoRA from positive
          `replacement_facts` / `source_text` + concise exact-term `glossary`.
        """
        working_draft = str(draft or "").strip()
        if not working_draft:
            raise ValueError("Provide a non-empty 'draft' to revise.")

        req_mode = (mode or "").strip().lower()
        if req_mode and req_mode not in ("auto", "atomic", "reroll_span", "reroll_full"):
            raise ValueError("Unsupported revise mode. Use 'atomic', 'reroll_span', or 'reroll_full'.")

        eff_facts = (replacement_facts or fix_facts or "").strip() or None
        has_reps = bool(replacements and len(replacements) > 0)
        has_span = bool((target_span and target_span.strip()) or paragraph_index is not None)
        has_reroll_intent = bool(eff_facts or (feedback and feedback.strip()) or has_span or req_mode in ("reroll_span", "reroll_full"))

        applied_info: dict[str, Any] | None = None
        if has_reps:
            applied_info = apply_atomic_replacements(working_draft, replacements or [])
            working_draft = applied_info["text"]

        # Pure atomic mode: instant $0 GPU fix, zero LoRA tokens touched outside replacement spans
        if req_mode == "atomic" or (has_reps and not has_reroll_intent and req_mode != "reroll_full"):
            if not has_reps:
                raise ValueError("mode='atomic' requires non-empty 'replacements'.")
            audit_ref = (source_text or draft).strip()
            faithfulness = _faithfulness_summary(
                audit_faithfulness_1to1(audit_ref, working_draft, glossary=glossary)
            )
            return {
                "text": working_draft,
                "revise_mode": "atomic",
                "applied_replacements": applied_info["applied"] if applied_info else [],
                "unmatched_replacements": applied_info["unmatched"] if applied_info else [],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "model": self.base_model,
                "voice_id": voice_id,
                "adapter_key": adapter_key,
                "adapter_load_ms": 0.0,
                "recipe_version": TRANSLATOR_RECIPE_VERSION,
                "sandbox_id": get_sandbox_id(),
                "cold_start": False,
                "backend": self.backend,
                "faithfulness": faithfulness,
            }

        # Span-level voice-LoRA re-roll (preserves surrounding paragraphs verbatim)
        span_loc = (
            None
            if req_mode == "reroll_full"
            else locate_target_span(working_draft, target_span=target_span, paragraph_index=paragraph_index)
        )
        if req_mode == "reroll_span" and span_loc is None:
            raise ValueError("mode='reroll_span' requires 'target_span' or 'paragraph_index'.")

        if span_loc is not None:
            await self.ensure_loaded()
            is_cold = self._served_requests == 0
            self._served_requests += 1

            adapter_dir, adapter_load_ms = await self._prepare_adapter(voice_id, adapter_key, adapter_url)
            adapter_meta = read_adapter_meta(adapter_dir)
            resolved_voice = voice_description
            if (
                adapter_dir is not None
                and resolved_voice == VOICE_PRE2022
                and isinstance(adapter_meta.get("voice_description"), str)
                and adapter_meta["voice_description"].strip()
            ):
                resolved_voice = adapter_meta["voice_description"].strip()

            fallback_fmt = str(voice_context_type or adapter_meta.get("context_type") or "prose").strip() or "prose"
            span_prompt, span_audit_src, span_tw, span_struct = build_revise_span_prompt(
                original_span=span_loc["span"],
                voice=resolved_voice,
                feedback=feedback,
                replacement_facts=replacement_facts,
                fix_facts=fix_facts,
                prefix=span_loc["prefix"],
                suffix=span_loc["suffix"],
                glossary=glossary,
                context=context,
                fmt=fmt,
                fallback_format=fallback_fmt,
                target_words=target_words,
                max_chars=max_chars,
            )
            eff_max_tokens = max(160, min(max_tokens, int(span_tw * 2.6 + 64)))
            is_single_para = "\n\n" not in span_loc["span"]
            is_mid_doc = bool(span_loc["prefix"].strip())
            span_forbidden = list(span_struct.get("forbidden_terms") or [])
            span_stops = list(TRANSLATION_STOP_SEQUENCES)
            eff_num_candidates = int(num_candidates)
            if self.backend not in ("vllm", "llamacpp") and span_tw >= 140:
                eff_num_candidates = min(eff_num_candidates, 4)

            safe_prompt, budget_info = enforce_context_budget(
                span_prompt,
                max_model_len=MAX_MODEL_LEN,
                max_new_tokens=eff_max_tokens,
                tokenizer=self.tokenizer,
                truncate_context=truncate_context,
            )
            raw_candidates, prompt_tokens, completion_tokens, cand_ppls, cand_logit_scores = await self._run_raw_generation(
                safe_prompt=safe_prompt,
                budget_info=budget_info,
                voice_id=voice_id,
                adapter_dir=adapter_dir,
                adapter_key=adapter_key,
                adapter_url=adapter_url,
                eff_max_tokens=eff_max_tokens,
                temperature=temperature,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                num_candidates=eff_num_candidates,
                stop_seqs=span_stops,
            )
            span_nli_scores = await self._score_candidates_nli(
                source_text=span_audit_src,
                candidates=raw_candidates,
                glossary=glossary,
            )
            selected = select_best_translation_candidate(
                raw_candidates,
                source_text=span_audit_src,
                target_words=span_tw,
                max_chars=max_chars,
                logit_scores=cand_logit_scores,
                cand_ppls=cand_ppls,
                nli_scores=span_nli_scores,
                glossary=glossary,
                is_short_copy=False,
                single_paragraph=is_single_para,
                join_paragraphs=False,
                avoid_text=span_loc["span"],
                is_span_reroll=True,
                is_mid_document=is_mid_doc,
                forbidden_terms=span_forbidden,
                fmt=span_struct["format"],
            )
            retry_used = False
            if self._needs_quality_retry(selected):
                retry_used = True
                retry_notes = ensure_anchors_in_notes(span_audit_src, strip_prose_to_choppy_notes(span_audit_src))
                retry_hint = (
                    f"Write ONE concise {'mid-document ' if is_mid_doc else ''}"
                    f"{'sentence' if span_tw <= 18 else 'paragraph'} (~{span_tw} words) "
                    "covering ONLY the exact facts below. No greeting, no extra paragraphs."
                )
                retry_prompt = build_prompt(
                    facts=retry_notes,
                    voice=resolved_voice,
                    target_words=span_tw,
                    fmt=span_struct["format"],
                    context=context,
                    glossary=glossary,
                    structure_hint=retry_hint,
                )
                safe_retry_prompt, retry_budget = enforce_context_budget(
                    retry_prompt,
                    max_model_len=MAX_MODEL_LEN,
                    max_new_tokens=eff_max_tokens,
                    tokenizer=self.tokenizer,
                    truncate_context=truncate_context,
                )
                retry_k = max(eff_num_candidates, 6) if self.backend in ("vllm", "llamacpp") else eff_num_candidates
                r_cands, r_pt, r_ct, r_ppls, r_logits = await self._run_raw_generation(
                    safe_prompt=safe_retry_prompt,
                    budget_info=retry_budget,
                    voice_id=voice_id,
                    adapter_dir=adapter_dir,
                    adapter_key=adapter_key,
                    adapter_url=adapter_url,
                    eff_max_tokens=eff_max_tokens,
                    temperature=min(float(temperature), 0.55),
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    num_candidates=retry_k,
                    stop_seqs=span_stops,
                )
                prompt_tokens += r_pt
                completion_tokens += r_ct
                r_nli = await self._score_candidates_nli(
                    source_text=span_audit_src,
                    candidates=r_cands,
                    glossary=glossary,
                )
                all_cands = list(raw_candidates) + list(r_cands)
                all_ppls = None
                if cand_ppls or r_ppls:
                    all_ppls = (list(cand_ppls) if cand_ppls else [0.0] * len(raw_candidates)) + (
                        list(r_ppls) if r_ppls else [0.0] * len(r_cands)
                    )
                all_logits = None
                if cand_logit_scores or r_logits:
                    all_logits = (
                        list(cand_logit_scores) if cand_logit_scores else [{} for _ in raw_candidates]
                    ) + (list(r_logits) if r_logits else [{} for _ in r_cands])
                all_nli = None
                if span_nli_scores or r_nli:
                    all_nli = (
                        list(span_nli_scores)
                        if span_nli_scores
                        else [{"contradiction_max": 0.0, "entailment_mean": 1.0, "unsupported_frac": 0.0}] * len(raw_candidates)
                    ) + (
                        list(r_nli)
                        if r_nli
                        else [{"contradiction_max": 0.0, "entailment_mean": 1.0, "unsupported_frac": 0.0}] * len(r_cands)
                    )
                selected = select_best_translation_candidate(
                    all_cands,
                    source_text=span_audit_src,
                    target_words=span_tw,
                    max_chars=max_chars,
                    logit_scores=all_logits,
                    cand_ppls=all_ppls,
                    nli_scores=all_nli,
                    glossary=glossary,
                    is_short_copy=False,
                    single_paragraph=is_single_para,
                    join_paragraphs=False,
                    avoid_text=span_loc["span"],
                    is_span_reroll=True,
                    is_mid_document=is_mid_doc,
                    forbidden_terms=span_forbidden,
                    fmt=span_struct["format"],
                )

            revised_span = selected["text"].strip()
            stitched = f"{span_loc['prefix']}{revised_span}{span_loc['suffix']}"
            # Audit against replacement_facts / fix_facts (when provided) so span faithfulness reflects requested facts
            full_faithfulness = (
                selected["faithfulness"]
                if eff_facts
                else (
                    _faithfulness_summary(audit_faithfulness_1to1(source_text, stitched, glossary=glossary))
                    if (source_text and source_text.strip())
                    else selected["faithfulness"]
                )
            )
            guards_out = dict(selected["guards"])
            if retry_used:
                guards_out["quality_retry_used"] = True
            return {
                "text": stitched,
                "revise_mode": "reroll_span",
                "locator": span_loc["locator"],
                "original_span": span_loc["span"],
                "revised_span": revised_span,
                "applied_replacements": applied_info["applied"] if applied_info else [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "model": self.base_model,
                "voice_id": voice_id,
                "adapter_key": adapter_key,
                "adapter_load_ms": adapter_load_ms,
                "recipe_version": str(adapter_meta.get("recipe_version") or TRANSLATOR_RECIPE_VERSION),
                "inferred_format": span_struct["format"],
                "sandbox_id": get_sandbox_id(),
                "cold_start": is_cold,
                "backend": self.backend,
                "guards": guards_out,
                "faithfulness": full_faithfulness,
            }

        # Full voice-LoRA re-roll: NEVER concatenate raw `feedback` into `Context:` for the pre-RLHF base model!
        reroll_source = (eff_facts or source_text or working_draft).strip()
        reroll_forbidden = extract_forbidden_terms_from_feedback(feedback)
        clean_ctx = (context or "").strip() or None
        res = await self.infer(
            voice_id=voice_id,
            adapter_key=adapter_key,
            adapter_url=adapter_url,
            source_text=reroll_source,
            voice_description=voice_description,
            fmt=fmt,
            voice_context_type=voice_context_type,
            target_words=target_words,
            max_chars=max_chars,
            context=clean_ctx,
            glossary=glossary,
            max_tokens=max_tokens,
            temperature=temperature,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            num_candidates=num_candidates,
            truncate_context=truncate_context,
            avoid_text=working_draft,
            forbidden_terms=reroll_forbidden,
        )
        res["revise_mode"] = "reroll_full"
        if applied_info:
            res["applied_replacements"] = applied_info["applied"]
        return res


# ==============================================================================
# 3. AUTHENTICATED FASTAPI SERVER (PORT 8000)
# ==============================================================================

try:
    from pydantic import BaseModel as _PydanticBaseModel
    from pydantic import Field as _PydanticField

    class InferRequest(_PydanticBaseModel):
        voice_id: str = _PydanticField(default="default", min_length=1, max_length=128)
        adapter_key: str | None = None
        adapter_url: str | None = None
        source_text: str | None = None
        draft: str | None = None
        mode: str = _PydanticField(default="auto", max_length=32)
        facts: str | None = None
        prompt: str | None = None
        voice_description: str = _PydanticField(default=VOICE_PRE2022, max_length=600)
        format: str = _PydanticField(default="auto", max_length=64)
        voice_context_type: str = _PydanticField(default="post", max_length=64)
        target_words: int | None = _PydanticField(default=None, ge=3, le=2000)
        max_chars: int | None = _PydanticField(default=None, ge=20, le=20000)
        context: str | None = None
        glossary: dict[str, str] | list[Any] | str | None = None
        max_tokens: int = _PydanticField(default=512, ge=16, le=8192)
        temperature: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["temperature"], ge=0.0, le=1.5)
        min_p: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["min_p"], ge=0.0, le=1.0)
        repetition_penalty: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["repetition_penalty"], ge=1.0, le=1.5)
        num_candidates: int = _PydanticField(default=DEFAULT_DECODE_CONFIG["num_candidates"], ge=1, le=12)
        truncate_context: bool = False

    class ReviseRequest(_PydanticBaseModel):
        voice_id: str = _PydanticField(default="default", min_length=1, max_length=128)
        adapter_key: str | None = None
        adapter_url: str | None = None
        draft: str = _PydanticField(min_length=1)
        source_text: str | None = None
        mode: str | None = _PydanticField(default=None, max_length=32)
        replacements: list[dict[str, Any]] | None = None
        target_span: str | None = None
        paragraph_index: int | None = None
        replacement_facts: str | None = None
        feedback: str | None = None
        fix_facts: str | None = None
        voice_description: str = _PydanticField(default=VOICE_PRE2022, max_length=600)
        format: str = _PydanticField(default="auto", max_length=64)
        voice_context_type: str = _PydanticField(default="post", max_length=64)
        target_words: int | None = _PydanticField(default=None, ge=3, le=2000)
        max_chars: int | None = _PydanticField(default=None, ge=20, le=20000)
        context: str | None = None
        glossary: dict[str, str] | list[Any] | str | None = None
        max_tokens: int = _PydanticField(default=512, ge=16, le=8192)
        temperature: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["temperature"], ge=0.0, le=1.5)
        min_p: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["min_p"], ge=0.0, le=1.0)
        repetition_penalty: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["repetition_penalty"], ge=1.0, le=1.5)
        num_candidates: int = _PydanticField(default=DEFAULT_DECODE_CONFIG["num_candidates"], ge=1, le=12)
        truncate_context: bool = False
except ImportError:  # pragma: no cover
    InferRequest = Any  # type: ignore[assignment,misc]
    ReviseRequest = Any  # type: ignore[assignment,misc]


def create_app(engine: DaytonaInferenceEngine | None = None) -> Any:
    """Create the authenticated Daytona FastAPI inference app (`GET /health`, `POST /infer`)."""
    from contextlib import asynccontextmanager
    from fastapi import Depends, FastAPI, Header, HTTPException, status
    from fastapi.responses import JSONResponse

    svc = engine or DaytonaInferenceEngine()

    @asynccontextmanager
    async def _lifespan(_app: Any):
        eager = os.environ.get("PROSODE_EAGER_LOAD", "false").strip().lower() in ("1", "true", "yes")
        if eager:
            svc.trigger_background_load()
        yield

    app = FastAPI(title="Prosode Daytona Multi-LoRA Inference Server", version="2.2.0", lifespan=_lifespan)

    def require_internal_auth(
        authorization: str | None = Header(default=None),
        x_prosode_secret: str | None = Header(default=None),
    ) -> None:
        expected = os.environ.get("PROSODE_INTERNAL_SECRET", "").strip()
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="PROSODE_INTERNAL_SECRET is not configured on inference server.",
            )
        provided = ""
        if authorization and authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()
        elif x_prosode_secret and x_prosode_secret.strip():
            provided = x_prosode_secret.strip()
        if not provided:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Bearer token (PROSODE_INTERNAL_SECRET).",
            )
        if not hmac.compare_digest(provided, expected):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid internal Bearer token.",
            )

    @app.get("/health", dependencies=[Depends(require_internal_auth)])
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "service": SERVICE_NAME,
            "provider": "daytona",
            "recipe_version": TRANSLATOR_RECIPE_VERSION,
            "sandbox_id": get_sandbox_id(),
            "ready": svc.ready,
            "backend": svc.backend,
            "model": svc.base_model,
            "nli_ready": svc.nli_ready,
            "nli_model": svc.nli_model_id if svc.enable_nli_guard else None,
            "allowed_base_models": list(ALLOWED_PURE_BASE_MODELS),
            "max_model_len": MAX_MODEL_LEN,
            "warm_inference": is_warm_inference(),
            "auto_stop_interval": get_auto_stop_interval(),
            "decode_defaults": DEFAULT_DECODE_CONFIG,
            "startup_ms": svc._startup_ms,
        }

    @app.post("/infer", dependencies=[Depends(require_internal_auth)])
    async def run_infer(req: InferRequest) -> Any:
        eff_source = (req.source_text or req.draft or "").strip() or None
        eff_facts = (req.facts or "").strip() or None
        eff_prompt = (req.prompt or "").strip() or None
        if not (eff_source or eff_facts or eff_prompt):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide at least one of 'source_text', 'draft', 'facts', or 'prompt'.",
            )

        try:
            preview_prompt, _, _, _, _ = _resolve_prompt_and_mode(
                recipe_version=HUMAN_FAITHFUL_V3_RECIPE,
                mode=req.mode,
                source_text=eff_source,
                facts=eff_facts,
                prompt=eff_prompt,
                voice_description=req.voice_description,
                target_words=req.target_words,
                fmt=req.format,
                context=req.context,
                glossary=req.glossary,
                fallback_format=req.voice_context_type,
            )
            enforce_context_budget(
                preview_prompt,
                max_model_len=MAX_MODEL_LEN,
                max_new_tokens=req.max_tokens,
                truncate_context=req.truncate_context,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        if not svc.ready:
            svc.trigger_background_load()
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                headers={"Retry-After": "15"},
                content={
                    "warming": True,
                    "retry_after_sec": 15,
                    "detail": "Model weights are still loading. Retry in ~15 seconds.",
                },
            )

        return await svc.infer(
            voice_id=req.voice_id,
            adapter_key=req.adapter_key,
            adapter_url=req.adapter_url,
            source_text=req.source_text,
            draft=req.draft,
            mode=req.mode,
            facts=req.facts,
            prompt=req.prompt,
            voice_description=req.voice_description,
            fmt=req.format,
            voice_context_type=req.voice_context_type,
            target_words=req.target_words,
            max_chars=req.max_chars,
            context=req.context,
            glossary=req.glossary,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            min_p=req.min_p,
            repetition_penalty=req.repetition_penalty,
            num_candidates=req.num_candidates,
            truncate_context=req.truncate_context,
        )

    @app.post("/revise", dependencies=[Depends(require_internal_auth)])
    async def run_revise(req: ReviseRequest) -> Any:
        req_mode = (req.mode or "").strip().lower()
        has_facts = bool((req.replacement_facts and req.replacement_facts.strip()) or (req.fix_facts and req.fix_facts.strip()))
        if not (
            (req.replacements and len(req.replacements) > 0)
            or has_facts
            or (req.feedback and req.feedback.strip())
            or (req.target_span and req.target_span.strip())
            or req.paragraph_index is not None
            or req.glossary
            or req_mode == "reroll_full"
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide 'replacements', 'replacement_facts', 'fix_facts', 'target_span', 'paragraph_index', 'glossary', or mode='reroll_full'.",
            )
        has_reps = bool(req.replacements and len(req.replacements) > 0)
        has_span = bool((req.target_span and req.target_span.strip()) or req.paragraph_index is not None)
        has_reroll_intent = bool(has_facts or (req.feedback and req.feedback.strip()) or has_span or req_mode in ("reroll_span", "reroll_full"))
        needs_gpu = not (req_mode == "atomic" or (has_reps and not has_reroll_intent))
        if needs_gpu and not svc.ready:
            svc.trigger_background_load()
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                headers={"Retry-After": "15"},
                content={
                    "warming": True,
                    "retry_after_sec": 15,
                    "detail": "Model weights are still loading. Retry in ~15 seconds.",
                },
            )
        try:
            return await svc.revise(
                voice_id=req.voice_id,
                adapter_key=req.adapter_key,
                adapter_url=req.adapter_url,
                draft=req.draft,
                source_text=req.source_text,
                mode=req.mode,
                replacements=req.replacements,
                target_span=req.target_span,
                paragraph_index=req.paragraph_index,
                replacement_facts=req.replacement_facts,
                feedback=req.feedback,
                fix_facts=req.fix_facts,
                voice_description=req.voice_description,
                fmt=req.format,
                voice_context_type=req.voice_context_type,
                target_words=req.target_words,
                max_chars=req.max_chars,
                context=req.context,
                glossary=req.glossary,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                min_p=req.min_p,
                repetition_penalty=req.repetition_penalty,
                num_candidates=req.num_candidates,
                truncate_context=req.truncate_context,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return app


def _build_default_app() -> Any:
    try:
        return create_app()
    except ImportError:  # pragma: no cover
        return None


app = _build_default_app()


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run(create_app(), host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
