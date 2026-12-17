#!/usr/bin/env python3
"""Zero-dependency Python stdio MCP server for self-hosted Prosode voice LoRAs.

Connects Claude Code, Cursor, Codex CLI, or any MCP client directly to a local
`engine/daytona_infer_server.py` instance without external MCP SDK packages.

For zero-GPU hosted usage instead, point your MCP client to:
  https://prosode.dev/v1/mcp
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = REPO_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import cleanroom  # noqa: E402

SERVER_NAME = "prosode-local"
SERVER_VERSION = "2.0.0"
PROTOCOL_VERSION = "2025-11-25"

INSTRUCTIONS = (
    "Self-hosted Prosode V2 voice LoRA MCP server (Two-Layer Architecture: pure-user pre-RLHF LoRA + distilled Voice Playbook). "
    "Before drafting, call get_voice_playbook to inspect the voice's post anatomy and bullet-prep rules. "
    "Pass choppy 5-12 word telegraphic fragments in notes (NEVER pre-written polished sentences, which cause verbatim echoing) "
    "with an explicit subject (I, you, they, @handle, or exact name) on EVERY bullet so POV never flips, "
    "define unfamiliar product/brand names or jargon in glossary, and pass return_candidates: 2+ (4 for non-English). "
    "Inspect faithfulness.issues and dropped_bullets before showing the user. "
    "Never rewrite Prosode output with a chat LLM; use revise_in_voice (atomic, delete_sentences, or reroll_span with positive replacement_facts)."
)

TOOLS = [
    {
        "name": "list_local_voices",
        "description": "List trained local Prosode LoRA adapters found in PROSODE_ADAPTERS_DIR.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_voice_playbook",
        "description": "Read the auto-distilled Prosode V2 Voice Playbook (post anatomy, bullet-prep rules, exemplars, Skill Markdown) from a local adapter's prosode_meta.json.",
        "inputSchema": {
            "type": "object",
            "required": ["voice"],
            "properties": {
                "voice": {"type": "string", "description": "Adapter folder name inside PROSODE_ADAPTERS_DIR or absolute path."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "preview_cleanroom",
        "description": "Dry-run the Zero-Orphan Cleanroom filter on candidate writing samples before training.",
        "inputSchema": {
            "type": "object",
            "required": ["samples"],
            "properties": {
                "samples": {"type": "array", "items": {"type": "string"}},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "draft_in_voice",
        "description": "Render choppy 5-12 word telegraphic notes (preferred) or translate complete factual source_text 1-to-1 into a local Prosode V2 voice LoRA.",
        "inputSchema": {
            "type": "object",
            "required": ["voice"],
            "properties": {
                "voice": {"type": "string", "description": "Adapter folder name inside PROSODE_ADAPTERS_DIR or absolute path."},
                "notes": {"type": "string", "description": "Choppy 5-12 word telegraphic fact bullets with explicit subjects on every bullet (preferred)."},
                "source_text": {"type": "string", "description": "Complete factual draft for 1-to-1 voice translation."},
                "format": {"type": "string", "default": "auto"},
                "context": {"type": "string"},
                "glossary": {"type": "object", "additionalProperties": {"type": "string"}},
                "person": {"type": "string", "enum": ["first", "second", "third"]},
                "target_words": {"type": "integer", "minimum": 3, "maximum": 2000},
                "max_words": {"type": "integer", "minimum": 3, "maximum": 2000},
                "max_chars": {"type": "integer", "minimum": 20, "maximum": 20000},
                "return_candidates": {"type": "integer", "minimum": 1, "maximum": 4, "default": 2},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "revise_in_voice",
        "description": "Fix a draft with atomic replacements, sentence deletions, or targeted span re-rolling (pass positive replacement_facts only).",
        "inputSchema": {
            "type": "object",
            "required": ["voice", "draft"],
            "properties": {
                "voice": {"type": "string"},
                "draft": {"type": "string"},
                "mode": {"type": "string", "enum": ["atomic", "delete_sentences", "reroll_span", "reroll_full"]},
                "replacements": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["find", "replace"],
                        "properties": {
                            "find": {"type": "string"},
                            "replace": {"type": "string"},
                            "count": {"type": "integer"},
                        },
                    },
                },
                "deletions": {"type": "array", "items": {"type": "string"}},
                "delete_sentences": {"type": "array", "items": {"type": "string"}},
                "delete_sentence_indices": {"type": "array", "items": {"type": "integer"}},
                "target_span": {"type": "string"},
                "paragraph_index": {"type": "integer"},
                "replacement_facts": {"type": "string"},
                "glossary": {"type": "object", "additionalProperties": {"type": "string"}},
            },
            "additionalProperties": False,
        },
    },
]


def _adapters_dir() -> Path:
    return Path(os.environ.get("PROSODE_ADAPTERS_DIR", str(REPO_ROOT / "adapters"))).resolve()


def _resolve_adapter(voice: str) -> tuple[str, str]:
    candidate = Path(voice)
    if candidate.is_dir() and (candidate / "adapter_config.json").is_file():
        return candidate.name, str(candidate.resolve())
    in_dir = _adapters_dir() / voice
    if in_dir.is_dir() and (in_dir / "adapter_config.json").is_file():
        return voice, str(in_dir.resolve())
    raise FileNotFoundError(f"Local adapter not found for voice '{voice}' in {_adapters_dir()}")


def _post_engine(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    base_url = os.environ.get("PROSODE_LOCAL_URL", "http://127.0.0.1:8000").rstrip("/")
    secret = os.environ.get("PROSODE_INTERNAL_SECRET", "local-dev-secret")
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {secret}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Engine HTTP {exc.code}: {body}") from exc


def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "list_local_voices":
        root = _adapters_dir()
        voices = []
        if root.is_dir():
            for child in sorted(root.iterdir()):
                if child.is_dir() and (child / "adapter_config.json").is_file():
                    meta_file = child / "prosode_meta.json"
                    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
                    voices.append({
                        "voice": child.name,
                        "path": str(child),
                        "base_model": meta.get("base_model"),
                        "recipe_version": meta.get("recipe_version"),
                        "clean_samples": meta.get("clean_samples"),
                        "has_playbook": bool(meta.get("playbook") or meta.get("playbook_markdown")),
                        "voice_description": meta.get("voice_description"),
                    })
        return {"adapters_dir": str(root), "voices": voices}

    if name == "get_voice_playbook":
        voice_id, adapter_path = _resolve_adapter(args["voice"])
        meta_file = Path(adapter_path) / "prosode_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
        return {
            "voice": voice_id,
            "recipe_version": meta.get("recipe_version"),
            "playbook_source": meta.get("playbook_source"),
            "playbook": meta.get("playbook"),
            "playbook_markdown": meta.get("playbook_markdown"),
        }

    if name == "preview_cleanroom":
        report = cleanroom.clean_corpus(args.get("samples") or [])
        return {
            "raw_count": report["raw_count"],
            "kept_count": report["kept_count"],
            "dropped_count": report["raw_count"] - report["kept_count"],
            "upsample_factor": report["upsample_factor"],
            "reasons": report["reasons"],
        }

    if name == "draft_in_voice":
        voice_id, adapter_path = _resolve_adapter(args["voice"])
        if not (args.get("notes") or args.get("source_text")):
            raise ValueError("Provide either 'notes' (choppy telegraphic bullets) or 'source_text'.")
        payload: dict[str, Any] = {
            "voice_id": voice_id,
            "adapter_key": adapter_path,
            "format": args.get("format", "auto"),
        }
        if args.get("notes"):
            payload["facts"] = args["notes"]
        if args.get("source_text"):
            payload["source_text"] = args["source_text"]
        for opt in ("context", "glossary", "person", "target_words", "max_words", "max_chars", "return_candidates"):
            if opt in args and args[opt] is not None:
                payload[opt] = args[opt]
        return _post_engine("/infer", payload)

    if name == "revise_in_voice":
        voice_id, adapter_path = _resolve_adapter(args["voice"])
        payload = {
            "voice_id": voice_id,
            "adapter_key": adapter_path,
            "draft": args["draft"],
        }
        for opt in (
            "mode",
            "replacements",
            "deletions",
            "delete_sentences",
            "delete_sentence_indices",
            "target_span",
            "paragraph_index",
            "replacement_facts",
            "glossary",
        ):
            if opt in args and args[opt] is not None:
                payload[opt] = args[opt]
        return _post_engine("/revise", payload)

    raise ValueError(f"Unknown tool: {name}")


def _write_message(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": INSTRUCTIONS,
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            result = _call_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            _write_message({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
            continue
        resp = handle_request(req)
        if resp is not None:
            _write_message(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
