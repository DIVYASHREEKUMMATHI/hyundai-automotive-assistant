# Hyundai Automotive Assistant (RAG)

Upload Hyundai PDF brochures, then chat with a consultant that answers only from them, with tables and page-level sources.

**Stack:** FastAPI · SQLite · pypdf · BM25 retrieval · Claude (answer synthesis) · vanilla JS frontend (served by the backend).

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...     # optional but needed for synthesized answers/tables
uvicorn app:app --reload                # http://localhost:8000
```
Without a key the app still retrieves and shows the matching brochure passages with sources.

## Configuration (env vars)
| Var | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | – | Enables LLM answers |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-6` | Model used |
| `DATA_DIR` | `data` | SQLite DB + PDFs (mount a persistent disk) |
| `ALLOW_SIGNUP` | `true` | Set `false` after creating reviewer accounts |
| `COOKIE_SECURE` | `false` | `true` behind HTTPS (Dockerfile sets it) |
| `MAX_UPLOAD_MB` | `40` | Upload limit |

## Deploy (Render / Railway / Fly)
Use the Dockerfile. Add a persistent disk mounted at `/data`, set `ANTHROPIC_API_KEY`, deploy. Then create a reviewer login, upload the brochures, and put the URL and credentials in your submission.

## How it works
1. **Auth:** PBKDF2-hashed passwords, server-side sessions in HttpOnly cookies; every `/api` route except login/register requires a session. Data is scoped per user.
2. **Ingestion:** upload → background task extracts text per page → ~110-word overlapping chunks stored in SQLite → model detected from filename/content (or set manually). Status: processing / ready / failed (e.g. scanned PDFs without text).
3. **Retrieval:** BM25 over the user's chunks. If the question names models ("Alcazar vs Creta") retrieval runs per model so each vehicle is represented. Variant questions get trim/fuel keywords added.
4. **Generation:** a strict prompt requires answers from the numbered excerpts only, citations like `[S2]`, comparison tables, "Not in brochure" for gaps, and an explicit statement when a model has no uploaded brochure.
5. **No-evidence guard:** if nothing relevant is retrieved, the app declines without calling the model.

## Limitations
- Lexical (BM25) retrieval, no embeddings: a synonym-heavy question may miss a passage. Upgrade path: add embeddings in `retrieve()`.
- Specification tables rendered as images in a PDF cannot be read (no OCR).
- SQLite suits one instance; use Postgres for scale. No rate limiting or password reset yet.
