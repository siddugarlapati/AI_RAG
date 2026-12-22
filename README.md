# AI_RAG — retrieval learning workbench

An educational project exploring retrieval-augmented generation architectures. The maintained **offline retrieval demo** in [demo/](demo/) lets you inspect how lexical retrieval selects passages before a model receives context.

## Try the demo

No credentials, external models, database, or uploads are required. Use the bundled fictional corpus and compare ranked passages, matched terms and source IDs. The displayed evidence is retrieved verbatim; this is **not** an LLM-generated answer or a calibrated confidence score.

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory demo
# open http://127.0.0.1:8080/
node --test tests/retrieval.test.mjs
```

The demo implements BM25 over a small in-memory corpus, query normalization, deterministic ordering, a bounded top-k, and an explicit no-match state. Tests exercise known sources, unknown terms, input limits, and deterministic results.

### GitHub Pages

The manual **Deploy retrieval demo** workflow publishes only `demo/`. To activate it, an owner selects GitHub Actions under Settings → Pages and runs the workflow on main. A live URL is not claimed until deployment succeeds.

## Original experimental platform

The historical FastAPI/LangChain implementation in `backend/`, the original frontend, and the architecture notes remain available for study. They are **not a production service**. The older feature guide describes designs and prototypes, not a verified inventory of working implementations. Several advanced strategies and generated project templates are incomplete. The legacy runtime accepts arbitrary database connection strings, does not isolate/authenticate tenants, writes user-controlled file names, and has unbounded parsing and provider requests. Do not start it on an internet-facing host, supply sensitive data or credentials, or execute generated code. Audio transcription may call external services. Legacy instructions and performance estimates are unverified.

Before any live backend rollout, require authenticated tenant isolation, server-owned provider credentials, safe bounded uploads/parsers, removal of arbitrary database connection access, explicit supported strategies, isolation of provider calls, rate limits, and end-to-end evaluation. No actual provider calls or public deployment have been verified in this upgrade.

MIT license; see [LICENSE](LICENSE).
