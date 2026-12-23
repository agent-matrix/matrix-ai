---
title: Matrix AI Public Chat
sdk: docker
app_port: 7860
---
# Agent Matrix public chat

Deploy this folder as its own Docker build context and Space root after review. The root service and its existing Hugging Face workflow remain separate. This server exposes only readiness and two public chat endpoints. It never mounts the planner, admin, indexing, agent or inbox APIs.

## Test locally

From widget_server, use Python 3.12 and a fresh virtual environment.

```bash
pip install -r requirements.txt
python -m unittest -v
python index_docs.py
WIDGET_ORIGIN=http://localhost:8000 uvicorn server:app --port 7860
```

Open /ready. Then POST to /v1/chat or /v1/chat/stream with JSON such as
`{"query":"How do I install Matrix CLI?","session_id":"01010101-1234-4567-8123-0123456789ab"}`.
Streaming sends provisional delta objects followed by the authoritative answer, sources and status, then [DONE]. Replace provisional output with the final answer. Each question is independent. Session IDs group traces only.

## Deployment checklist

1. Build with `docker build -t matrix-widget .` in this folder. The image includes a keyword snapshot of exactly the public README revisions listed in sources.json. Review the allowlist before release. Update a SHA and rebuild to refresh. Remove revoked sources and replace affected snapshots and caches promptly.
2. Stage on the intended matrix-ai-server Space after checking the existing Space contents. Use port 7860 and one worker. WIDGET_ORIGIN defaults to https://agent-matrix.github.io. Confirm the direct HTTPS hostname before enabling the website. Do not copy model or database keys into frontend code or build arguments.
3. For generation, set OLLABRIDGE_URL to the trusted OpenAI-compatible base ending in /v1, OLLABRIDGE_MODEL to a streaming model and OLLABRIDGE_API_KEY as a secret. The default base is https://ruslanmv-ollabridge-cloud.hf.space/v1. With no model the service returns excerpts. Citation numbers are checked for range only. Review factual support independently.
4. For Langfuse set LANGFUSE_BASE_URL to the correct region and provide LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY as secrets. Verify a matrix-chat trace containing matrix-knowledge and ollabridge observations on a real query. Only operational metadata and a random session ID are explicitly traced. Never enable automatic HTTP payload logging. The inference provider receives questions and public excerpts.
5. For hybrid search set MK_VECTOR_PROVIDER=qdrant, QDRANT_URL to the cluster HTTPS origin on port 443, QDRANT_API_KEY as a secret, EMBED_URL and EMBED_MODEL to a trusted compatible endpoint and model. Embeddings use the same OLLABRIDGE_API_KEY. Keep a persistent writable KB_PATH, for example /data/public.db on an attached volume. Run index_docs.py once with those settings or use INDEX_ON_START=1 on one instance. This opt-in refresh contacts GitHub and can incur embedding charges. Avoid repeated publications on ephemeral storage. Back up the SQLite database together with its remote version. Use a separate public-only database. Roll back to MK_VECTOR_PROVIDER=sqlite and the bundled snapshot if needed.
6. Confirm /ready reports the expected document count, generation mode and tracing configuration. Test citations, an unsupported query and a disconnected model. Verify the frontend origin, quota behavior and privacy notice before launch.

There is a per-process limit of 15 requests per direct peer and 60 total per minute. A proxy may share one peer address. Add a trusted edge limiter, connection and request deadlines, budget alerts and a kill switch for production traffic. CORS is a browser control and cannot authenticate users.
