# rag-ops-agent

A small, vendor-neutral starter for building a retrieval-augmented operations assistant.
It combines hybrid search, allowlisted read-only tools, an OpenAI-compatible model client,
and an OpenAI-style chat endpoint.

> This repository is a clean-room implementation. It contains no code, data, documents,
> commands, assets, branding, infrastructure details, or Git history from any employer or
> customer project.

## Why this exists

Operations assistants are useful when they can answer from runbooks and inspect status,
but dangerous when a model can mutate production systems without controls. This starter
keeps the useful pieces intentionally small and makes the safety boundary visible:

- in-memory BM25 and vector retrieval with reciprocal-rank fusion
- an OpenAI-compatible client for local vLLM, Ollama-compatible gateways, or hosted APIs
- allowlisted, read-only tools with strict JSON schemas
- a FastAPI `/v1/chat/completions` endpoint with optional SSE output
- public example runbooks, tests, linting, CI, and a container image

The included hash embedding is deterministic and dependency-free, but it is only a demo.
Replace it with a real embedding model before evaluating retrieval quality.

## Quick start

Requirements: Python 3.11+ and an OpenAI-compatible chat-completions endpoint.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
pytest
rag-ops-agent
```

The API listens on `http://localhost:8080` by default.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"How should I check service health?"}]}'
```

Container usage:

```bash
docker build -t rag-ops-agent .
docker run --rm -p 8080:8080 --env-file .env rag-ops-agent
```

## Architecture

```text
Client
  -> FastAPI OpenAI-style endpoint
  -> OpsAgent
       -> hybrid retrieval over public Markdown runbooks
       -> OpenAI-compatible chat model
       -> allowlisted read-only tools
```

`HybridRetriever` keeps storage local for clarity. Production adapters can replace it with
Qdrant, PostgreSQL/pgvector, OpenSearch, or another search service. `ToolRegistry` refuses
non-read-only registrations so command execution cannot be enabled accidentally.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `RAG_OPS_LLM_BASE_URL` | `http://localhost:8000/v1` | OpenAI-compatible API base URL |
| `RAG_OPS_LLM_API_KEY` | `local-development-key` | API key; use a secret store in production |
| `RAG_OPS_LLM_MODEL` | `local-model` | Served chat model name |
| `RAG_OPS_KNOWLEDGE_DIR` | `examples/knowledge` | Public Markdown knowledge directory |
| `RAG_OPS_RETRIEVAL_TOP_K` | `4` | Context documents per query |
| `RAG_OPS_MAX_TOOL_STEPS` | `3` | Maximum tool-call rounds |

## Adding a tool

Register a `ToolDefinition` in `build_default_tools`. Keep it read-only. A real mutating
tool needs a separate approval workflow, strong identity, authorization, idempotency,
argument validation, audit logs, and rollback procedures. See [SECURITY.md](SECURITY.md).

## Clean-room scope

This repository deliberately excludes organization-specific integrations, operational command
catalogs, recovery manuals, deployment topology, private assets, and historical commits.
It was published from an independent orphan history after ownership and security checks.

## License

[Apache License 2.0](LICENSE)

Copyright 2026 **Zeta4Lab**

- Representative: Kangyou Choi
- https://zeta4.net

See [NOTICE](NOTICE) for attribution and clean-room scope details.
