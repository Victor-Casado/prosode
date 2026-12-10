#!/usr/bin/env python3
"""Prosode Local CLI: clean samples, train private voice LoRAs, serve, draft, and revise.

Wraps the core Prosode ML engine (`cleanroom.py`, `daytona_train_job.py`,
`daytona_infer_server.py`) so humans and coding agents can run the entire
pipeline on any local or cloud CUDA GPU without R2 or Daytona accounts.

Examples:
  python engine/prosode_cli.py clean samples.jsonl
  python engine/prosode_cli.py train --voice pm_slack --samples samples.jsonl --output ./adapters/pm_slack
  python engine/prosode_cli.py serve --port 8000
  python engine/prosode_cli.py draft --adapter ./adapters/pm_slack --text "We need to migrate the billing webhook..."
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import cleanroom  # noqa: E402


def _load_samples_file(path: Path) -> list[str | dict[str, Any]]:
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    if raw[0] in ("[", "{"):
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and isinstance(parsed.get("samples"), list):
            return parsed["samples"]
    return [blk.strip() for blk in raw.split("\n\n") if blk.strip()]


def cmd_clean(args: argparse.Namespace) -> int:
    samples = _load_samples_file(Path(args.samples))
    report = cleanroom.clean_corpus(samples)
    summary = {
        "raw_count": report["raw_count"],
        "kept_count": report["kept_count"],
        "dropped_count": report["raw_count"] - report["kept_count"],
        "upsample_factor": report["upsample_factor"],
        "reasons": report["reasons"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "\n".join(json.dumps(s, ensure_ascii=False) for s in report["samples"]) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(report['samples'])} clean samples -> {out_path}", file=sys.stderr)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    samples_path = Path(args.samples).resolve()
    if not samples_path.is_file():
        print(f"Error: samples file not found: {samples_path}", file=sys.stderr)
        return 1

    base_model = cleanroom.validate_pure_base_model(args.base_model)
    out_dir = Path(args.output or f"./adapters/{args.voice}").resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    job = {
        "job_id": f"local_{args.voice}",
        "voice_id": args.voice,
        "voice_description": args.voice_desc,
        "base_model": base_model,
        "samples_file": str(samples_path),
        "output_dir": str(out_dir),
        "format": args.format,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "r2_upload": False,
    }
    cmd = [
        sys.executable,
        str(ENGINE_DIR / "daytona_train_job.py"),
        "--job-json",
        json.dumps(job, ensure_ascii=False),
    ]
    env = os.environ.copy()
    if args.low_vram:
        env["PROSODE_LOW_VRAM"] = "1"
    print(f"[prosode] Training '{args.voice}' on pure pre-RLHF base {base_model} -> {out_dir}")
    res = subprocess.run(cmd, env=env)
    if res.returncode == 0 and args.gguf:
        return convert_adapter_to_gguf(out_dir, base_model, args.llamacpp_dir)
    return int(res.returncode)


def convert_adapter_to_gguf(adapter_dir: Path, base_model: str, llamacpp_dir: str | None) -> int:
    """Write <adapter_dir>/adapter.gguf for the llamacpp backend with llama.cpp's own converter."""
    if not llamacpp_dir:
        print("Error: pass --llamacpp-dir or set PROSODE_LLAMACPP_DIR to a llama.cpp checkout", file=sys.stderr)
        return 1
    from huggingface_hub import snapshot_download

    base_dir = snapshot_download(base_model, allow_patterns=["*.json", "*.txt", "*.jinja"])
    cmd = [
        sys.executable,
        str(Path(llamacpp_dir) / "convert_lora_to_gguf.py"),
        "--base", base_dir,
        "--outtype", "f16",
        "--outfile", str(adapter_dir / "adapter.gguf"),
        str(adapter_dir),
    ]
    return int(subprocess.run(cmd).returncode)


def cmd_to_gguf(args: argparse.Namespace) -> int:
    adapter_dir = Path(args.adapter).resolve()
    meta_path = adapter_dir / "prosode_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return convert_adapter_to_gguf(adapter_dir, meta.get("base_model") or args.base_model, args.llamacpp_dir)


def cmd_serve(args: argparse.Namespace) -> int:
    env = os.environ.copy()
    secret = args.secret or env.get("PROSODE_INTERNAL_SECRET") or "local-dev-secret"
    env["PROSODE_INTERNAL_SECRET"] = secret
    env["PROSODE_BASE_MODEL"] = cleanroom.validate_pure_base_model(args.base_model)
    if args.eager:
        env["PROSODE_EAGER_LOAD"] = "true"
    if args.backend:
        env["PROSODE_INFER_BACKEND"] = args.backend
    if args.llamacpp_url:
        env["PROSODE_LLAMACPP_URL"] = args.llamacpp_url
    print(f"[prosode] Serving local multi-LoRA inference on http://{args.host}:{args.port}")
    print(f"[prosode] Base model: {env['PROSODE_BASE_MODEL']}")
    print("[prosode] Set PROSODE_INTERNAL_SECRET in your client to authenticate.")
    cmd = [
        sys.executable,
        str(ENGINE_DIR / "daytona_infer_server.py"),
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    res = subprocess.run(cmd, env=env)
    return int(res.returncode)


def _post_local_api(url: str, path: str, payload: dict[str, Any], secret: str) -> dict[str, Any]:
    endpoint = f"{url.rstrip('/')}{path}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {secret}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {endpoint}: {body}") from exc


def cmd_draft(args: argparse.Namespace) -> int:
    adapter_path = str(Path(args.adapter).resolve()) if args.adapter else None
    text = args.text
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
    if not text:
        print("Error: provide --text or --text-file", file=sys.stderr)
        return 1

    voice_id = args.voice_id or (Path(adapter_path).name if adapter_path else "default")
    payload: dict[str, Any] = {
        "voice_id": voice_id,
        "adapter_key": adapter_path,
        "source_text": text,
        "format": args.format,
    }
    if args.context:
        payload["context"] = args.context
    if args.glossary:
        payload["glossary"] = json.loads(args.glossary)
    if args.target_words:
        payload["target_words"] = args.target_words

    secret = args.secret or os.environ.get("PROSODE_INTERNAL_SECRET", "local-dev-secret")
    resp = _post_local_api(args.url, "/infer", payload, secret)
    if args.json:
        print(json.dumps(resp, indent=2, ensure_ascii=False))
    else:
        print(resp.get("text", ""))
    return 0


def cmd_revise(args: argparse.Namespace) -> int:
    adapter_path = str(Path(args.adapter).resolve()) if args.adapter else None
    voice_id = args.voice_id or (Path(adapter_path).name if adapter_path else "default")
    payload: dict[str, Any] = {
        "voice_id": voice_id,
        "adapter_key": adapter_path,
        "draft": args.draft,
    }
    if args.mode:
        payload["mode"] = args.mode
    if args.replacements:
        payload["replacements"] = json.loads(args.replacements)
    if args.target_span:
        payload["target_span"] = args.target_span
    if args.paragraph_index is not None:
        payload["paragraph_index"] = args.paragraph_index
    if args.replacement_facts:
        payload["replacement_facts"] = args.replacement_facts

    secret = args.secret or os.environ.get("PROSODE_INTERNAL_SECRET", "local-dev-secret")
    resp = _post_local_api(args.url, "/revise", payload, secret)
    if args.json:
        print(json.dumps(resp, indent=2, ensure_ascii=False))
    else:
        print(resp.get("text", ""))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    adapters_dir = Path(args.adapters_dir).resolve()
    voices: list[dict[str, Any]] = []
    if adapters_dir.is_dir():
        for child in sorted(adapters_dir.iterdir()):
            if child.is_dir() and (child / "adapter_config.json").is_file():
                meta_path = child / "prosode_meta.json"
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
                voices.append({
                    "voice_id": meta.get("voice_id") or child.name,
                    "path": str(child),
                    "base_model": meta.get("base_model"),
                    "clean_samples": meta.get("clean_samples"),
                    "voice_description": meta.get("voice_description"),
                })
    print(json.dumps({"adapters_dir": str(adapters_dir), "voices": voices}, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Prosode local CLI for private voice LoRA training and inference.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_clean = sub.add_parser("clean", help="Run Zero-Orphan Cleanroom filter on a samples file.")
    p_clean.add_argument("samples", help="Path to JSONL, JSON, or blank-line-separated TXT samples.")
    p_clean.add_argument("--out", help="Optional output JSONL path for cleaned samples.")
    p_clean.set_defaults(func=cmd_clean)

    p_train = sub.add_parser("train", help="Train a private voice LoRA on a pure pre-RLHF base model.")
    p_train.add_argument("--voice", required=True, help="Voice slug (e.g. pm_slack, cold_email).")
    p_train.add_argument("--samples", required=True, help="Path to user writing samples (20-200 recommended).")
    p_train.add_argument("--output", help="Output directory for LoRA adapter (default: ./adapters/<voice>).")
    p_train.add_argument("--voice-desc", default="Direct, natural personal writing voice.")
    p_train.add_argument("--base-model", default=cleanroom.DEFAULT_BASE_MODEL)
    p_train.add_argument("--format", default="post")
    p_train.add_argument("--lora-r", type=int, default=16)
    p_train.add_argument("--lora-alpha", type=int, default=32)
    p_train.add_argument("--epochs", type=int, default=2)
    p_train.add_argument("--lr", type=float, default=1.5e-4)
    p_train.add_argument("--low-vram", action="store_true", help="Train in 4-bit on an 8 GB GPU (slower).")
    p_train.add_argument("--gguf", action="store_true", help="Also write adapter.gguf for the llamacpp backend.")
    p_train.add_argument("--llamacpp-dir", default=os.environ.get("PROSODE_LLAMACPP_DIR"))
    p_train.set_defaults(func=cmd_train)

    p_gguf = sub.add_parser("to-gguf", help="Convert a trained adapter to adapter.gguf for the llamacpp backend.")
    p_gguf.add_argument("adapter", help="Path to a trained LoRA adapter directory.")
    p_gguf.add_argument("--base-model", default=cleanroom.DEFAULT_BASE_MODEL)
    p_gguf.add_argument("--llamacpp-dir", default=os.environ.get("PROSODE_LLAMACPP_DIR"))
    p_gguf.set_defaults(func=cmd_to_gguf)

    p_serve = sub.add_parser("serve", help="Start local FastAPI multi-LoRA + NLI reranking server.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--base-model", default=cleanroom.DEFAULT_BASE_MODEL)
    p_serve.add_argument("--secret", default=None)
    p_serve.add_argument("--eager", action="store_true", help="Load base model weights immediately at boot.")
    p_serve.add_argument("--backend", choices=["auto", "vllm", "transformers", "llamacpp"], default=None)
    p_serve.add_argument("--llamacpp-url", default=None, help="llama-server URL (default http://127.0.0.1:8080).")
    p_serve.set_defaults(func=cmd_serve)

    p_draft = sub.add_parser("draft", help="Translate source text into a trained voice via local server.")
    p_draft.add_argument("--adapter", required=True, help="Path to local LoRA adapter directory.")
    p_draft.add_argument("--voice-id", default=None)
    p_draft.add_argument("--text", default=None, help="Complete factual source text to translate into voice.")
    p_draft.add_argument("--text-file", default=None, help="Read source text from file.")
    p_draft.add_argument("--format", default="auto")
    p_draft.add_argument("--context", default=None)
    p_draft.add_argument("--glossary", default=None, help='JSON dict, e.g. \'{"Prosode": "voice adapter tool"}\'')
    p_draft.add_argument("--target-words", type=int, default=None)
    p_draft.add_argument("--url", default=os.environ.get("PROSODE_LOCAL_URL", "http://127.0.0.1:8000"))
    p_draft.add_argument("--secret", default=None)
    p_draft.add_argument("--json", action="store_true", help="Print full JSON response including guard scores.")
    p_draft.set_defaults(func=cmd_draft)

    p_rev = sub.add_parser("revise", help="Patch or re-roll a draft without AI rewriting.")
    p_rev.add_argument("--adapter", required=True, help="Path to local LoRA adapter directory.")
    p_rev.add_argument("--voice-id", default=None)
    p_rev.add_argument("--draft", required=True, help="Existing Prosode draft text.")
    p_rev.add_argument("--mode", choices=["atomic", "reroll_span", "reroll_full"], default=None)
    p_rev.add_argument("--replacements", default=None, help='JSON list: [{"find":"old","replace":"new"}]')
    p_rev.add_argument("--target-span", default=None)
    p_rev.add_argument("--paragraph-index", type=int, default=None)
    p_rev.add_argument("--replacement-facts", default=None)
    p_rev.add_argument("--url", default=os.environ.get("PROSODE_LOCAL_URL", "http://127.0.0.1:8000"))
    p_rev.add_argument("--secret", default=None)
    p_rev.add_argument("--json", action="store_true")
    p_rev.set_defaults(func=cmd_revise)

    p_list = sub.add_parser("list", help="List trained local LoRA adapters.")
    p_list.add_argument("--adapters-dir", default=os.environ.get("PROSODE_ADAPTERS_DIR", "./adapters"))
    p_list.set_defaults(func=cmd_list)

    return ap


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
