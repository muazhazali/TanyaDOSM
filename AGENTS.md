# AGENTS.md

Natural-language analytics assistant for official DOSM statistics. `data/catalogue.json` holds **169 curated datasets** across 12 domains (demography, labour markets, prices, national accounts, households, education, environment, economic sectors, public safety, statistical indicators, data dictionaries, metadata). FastAPI + LangGraph backend (`src/askdosm`), React 19/Vite + Tailwind 4 + Recharts frontend (`frontend`). The README documents the project; this file records only what an agent is likely to get wrong.

## Environment (strict)

- Python **must be 3.14.x** (`requires-python = ">=3.14,<3.15"`); importing `askdosm` rejects other interpreters (`src/askdosm/runtime.py`).
- Frontend: Node 24 + **pnpm 10.15.0 via Corepack**. The only lockfile is `frontend/pnpm-lock.yaml` — never generate npm/Yarn lockfiles.
- Python deps via `uv` (`uv.lock`); run commands through `uv run` and do not activate `.venv`.
- `.env` (from `.env.example`) needs `ASKDOSM_OLLAMA_API_KEY`; Cloudflare vars are optional, and semantic reranking is off unless `ASKDOSM_ENABLE_SEMANTIC_SEARCH=true`.
- `corepack enable` may fail writing shims to `C:\Program Files\nodejs` without admin. If so, set `COREPACK_HOME` to a user-writable dir and call `corepack pnpm@10.15.0 <cmd>`; the global `pnpm` may be a different version.

## Commands

Run backend commands, tests, and scripts from the repository root: `data/`, `.env`, `.askdosm-cache`, and the `frontend/dist` mount are all resolved relative to the current directory.

```powershell
uv sync
pnpm --dir frontend install --frozen-lockfile
uv run uvicorn askdosm.api.app:app --reload   # API on :8000
pnpm --dir frontend dev                      # Vite on :5173, proxies /api -> :8000
```

Verification (offline by default; no Python linter or formatter is configured):

```powershell
uv run pytest
pnpm --dir frontend test        # Vitest/jsdom
pnpm --dir frontend typecheck
pnpm --dir frontend lint
pnpm --dir frontend build       # runs tsc -b first; type errors fail the build
```

- E2E: `pnpm --dir frontend test:e2e` needs a prior `build`; Playwright starts `vite preview` on :4173 and mocks the API, so no backend is required.
- Live tests are opt-in and hit real DOSM/Ollama Cloud/Cloudflare: `$env:ASKDOSM_RUN_LIVE_TESTS="1"; uv run pytest -m integration`.
- `uv run python evals/evaluate.py` validates the 50-question benchmark structure; live scoring is intentionally not wired in (costs API calls). `evals/score.py` and `evals/diagnose*.py` are opt-in helpers.
- `uv run python scripts/prefetch_datasets.py [--dataset ID] [--force-refresh]` downloads source Parquet files into the cache (needs network).

## Architecture invariants (do not break)

- **The LLM never emits executable code/SQL.** It produces structured intent + a constrained query plan; dataset IDs, columns, metrics, filters, and ops are validated against `data/catalogue.json`. Validation allows at most two replans (`ASKDOSM_MAX_RETRIES`, distinct from `ASKDOSM_PROVIDER_MAX_RETRIES`, which retries transient provider failures).
- **One dataset per answer.** Questions that require combining two different datasets are rejected. A single dataset may still return many rows, entities, or periods (comparisons, rankings, trends).
- **Catalogue registration is curated.** Only `data/catalogue.json` is runtime source; `catalogue_entries_auto*.json`, `catalogue_candidates.json`, and `*.bak` are gitignored crawler scratch. A new dataset requires a reviewed `DatasetDefinition` entry (dimensions, measures/units, filters, aliases, expected schema); monitor discoveries stay "awaiting review" and must never be auto-registered.
- **Catalogue metadata is display/context only.** `start_date`/`end_date`/`row_count` come from the source Parquet and `caveats` are per-dataset interpretation notes; never invent them or use them to fabricate values.
- **Privacy boundary:** DataFrames, API keys, prompts, raw model output, and hidden reasoning must never appear in SSE events or the SQLite run store. Only sanitized events go to the browser (`src/askdosm/api`).
- **Single-process, single-run queue.** `ASKDOSM_MAX_CONCURRENT_RUNS=1` is backed by an in-process asyncio queue; do not run uvicorn with multiple workers. Restart marks unfinished runs `interrupted`.
- **Follow-ups are resolved outside the graph.** For a conversation, `RunManager` feeds up to six prior completed turns to `TanyaDOSMService.resolve_question`, stores the resulting standalone question, then runs the graph on that question only; prior runs are never supplied to the graph.
- Population/CPI sources apply default `overall` filters unless a breakdown is explicitly requested.
- Fail explicitly (no invented values) when schemas change or no records match.

## Question routing (three intent lanes)

`QuestionIntent.kind` (`src/askdosm/models.py`) selects the path from `parse_question` (`src/askdosm/agent/graph.py`):

- `data` (default) — a statistics question: search catalogue → select → inspect → plan → execute → validate → answer.
- `capability` — greetings / "what data do you have": `answer_capability` lists catalogue domains from metadata.
- `project` — questions about the assistant itself ("what model are you", "where does the data come from", "is this accurate"): `answer_project` answers **only** from curated `data/assistant-facts.json` (EN/MS). Unmatched project questions fall back to the capability answer. Project/capability replies are rephrased by the LLM from the supplied facts (`ASKDOSM_NATURAL_PROJECT_ANSWERS`, default on) with a grounding guard that rejects any number absent from the facts and falls back to the curated text. Never free-generate project facts — add/edit entries in that JSON file instead.

Matching strictness is tunable: `ASKDOSM_MIN_MATCH_SCORE` (default `0.10`) is the floor for a plausible dataset match; `ASKDOSM_CLARIFICATION_GAP` (default `0.03`) controls when a cross-domain near-tie asks for clarification. Vague-but-answerable questions proceed with an **assumptions** note rather than being refused. Filler words are filtered in `catalogue.search_lexical` (`STOPWORDS`).

Catalogue lookup is lexical by default. Set `ASKDOSM_ENABLE_SEMANTIC_SEARCH=true` (requires Cloudflare credentials) to rerank lexical matches with embeddings; failure falls back to lexical.

## Naming gotcha

The project is branded **TanyaDOSM**, but the Python package is `askdosm`, env vars are prefixed `ASKDOSM_`, and the cache dir is `.askdosm-cache/`. These are retained for backward compatibility — do not rename them.

## Other notes

- `.askdosm-cache/` holds dataset Parquet caches, catalogue-monitor state, and the runs SQLite DB; it is runtime state, not source.
- Run-store migrations are inline in `src/askdosm/api/store.py` (raw `CREATE TABLE`/`ALTER TABLE`, no Alembic); preserve existing rows when adding columns.
- Deployment: systemd unit at `deploy/tanyadosm.service` (runs from `/opt/tanyadosm` with `.venv/bin/uvicorn`); needs only outbound HTTPS to `api.ollama.com` / `api.cloudflare.com` (no GPU).
