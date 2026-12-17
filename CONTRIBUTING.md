# Contributing to Prosode

Contributions are welcome, especially around local GPU support (`llama.cpp`, QLoRA, lower VRAM cards, Apple Silicon), MCP client integrations, cleanroom heuristics, and detector benchmarks.

## Design Invariants

Before changing the engine or inference pipeline, keep these rules intact:

1. **Pure pre-RLHF base models only** (e.g., `Qwen/Qwen3.5-9B-Base`). Never swap in an instruct/chat/RLHF model for prose rendering.
2. **Never rewrite final prose with a chat model.** Edits go through atomic patches or single-span re-rolls from factual notes.
3. **Preserve exact facts and anchors.** Numbers, dollar amounts, names, and URLs in input notes must survive unchanged.

## Running Tests Locally

### Python engine (CPU-only, no CUDA required)

```bash
pip install pytest fastapi httpx pydantic
pytest engine/test_backend.py -v
python -m py_compile mcp/local_mcp_server.py
```

### Cloudflare Worker MCP & OAuth tests (Node 22+)

```bash
node server/test_mcp_v2.mjs
node server/test_oauth_and_retrain.mjs
```

## Opening a Pull Request

1. Fork the repository and create a topic branch off `main`.
2. Keep PRs focused on one change with clear before/after notes.
3. Run the unit tests above and mention what hardware/OS you tested on (especially for GPU/quantization changes).
