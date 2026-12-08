# Aranca Growth Advisory — Competitive Intelligence Platform

An AI-assisted competitive intelligence workspace for **Aranca Growth Advisory**. It monitors competitor news across **US, KSA, UAE, India, and Japan**, turns relevant coverage into structured business signals, supports human review, and helps Practice Leaders explore evidence and generate briefings.

## What the application does

The project has four connected workflows:

1. **Prepare the knowledge base:** Load the Aranca profile and competitor watchlist; optionally add sample events or run a baseline scan.
2. **Run a live scan:** Collect news, screen it, check duplicates, extract signals, and save the results.
3. **Review and manage intelligence:** Approve or reject pending signals, resolve possible duplicate articles, manage competitors, and upload reference documents.
4. **Ask and brief:** Search intelligence with Hybrid Q&A or generate a regional Daily Brief from approved signals.

## Key Features

* **Multi-region monitoring:** Scan active competitors in the US, KSA, UAE, India, and Japan using Google News RSS and DuckDuckGo news search.
* **Staged live-scan pipeline:** Collect articles; canonicalize URLs and skip previously processed items; screen titles and snippets for relevance and materiality; compare candidates with recent events; safely fetch article text; detect exact and near-duplicate article content; extract structured signals; and save results with processing status.
* **Two levels of duplicate handling:** URL and event-level semantic checks reduce repeat stories. Normalized article-text hashes catch exact copies; word-shingle similarity can auto-merge strong matches or send uncertain matches to the duplicate-review queue.
* **Human review:** Review pending signals before briefing use. Compare possible duplicate articles and choose whether to merge them or keep both.
* **Article-aware Hybrid Q&A:** Search indexed article passages and event summaries with FTS5 and vector similarity, combine rankings with Reciprocal Rank Fusion (RRF), and return answers with citations and evidence excerpts. It searches approved signals first and can fall back to pending signals only when no approved signals are available.
* **Daily Briefs:** Create structured regional highlights and recommended actions from approved signals.
* **Reference documents:** Upload PDF, TXT, or Markdown documents. Uploaded signals enter `PENDING_REVIEW` so a person can verify them before use.
* **Signal Radar and exports:** Filter by competitor, region, and tracking pillar; search signals; expand their details; and export formula-safe CSV.
* **SQLite storage:** Keep signals, run records, article content, chunks, embeddings, and full-text indexes together in a local SQLite database.

## End-to-end workflow

```
SEED / SETUP (one-time or when configuration changes)
  Aranca profile + competitor watchlist + optional sample events
                             |
                             v
LIVE SCAN
  Active watchlist -> RSS/DDGS collection -> URL canonicalization and seen-URL check
  -> relevance/materiality screening (title + snippet)
  -> event-level semantic duplicate check
  -> safe article fetch and text extraction
  -> normalized-text hash check -> near-duplicate comparison
  -> structured signal extraction and grounding checks
  -> SQLite events, article text, chunks, embeddings, FTS5 index, and run status
                             |
                +------------+------------------+
                v                               v
        HUMAN REVIEW                  APPROVED INTELLIGENCE
  Pending signals / possible                |
  duplicate article decisions               +-- Signal Radar and CSV export
                                             +-- Hybrid Q&A with cited evidence
                                             +-- Regional Daily Brief

UPLOAD PDF / TXT / MD -> extract text and create signal -> PENDING_REVIEW -> HUMAN REVIEW
```

The seed/setup path is separate from a live scan. The live scan is orchestrated as a LangGraph pipeline with four main nodes: `collect`, `gate_and_dedupe`, `enrich_articles`, and `extract_and_store`. Article content hashes are calculated from normalized article text—not from the headline. For implementation thresholds and migration instructions, see [Rebuilding stored article chunks](#rebuilding-stored-article-chunks).

### Where to use each feature

| Page | What you can do |
|---|---|
| **Signal Radar** (`/`) | Browse, filter, search, expand, and export saved signals. Start a scan and check its progress. |
| **Review & Approvals** (`/approvals`) | Approve or reject pending signals; resolve possible duplicate articles as the same or distinct. |
| **Executive Briefing** (`/briefing`) | Ask questions using Hybrid Q&A, inspect cited evidence, or generate a Daily Brief for a region. |
| **Upload & Watchlist** (`/manage`) | Add competitors to the watchlist and upload PDF, TXT, or Markdown reference documents. |

### How the modules fit together

* **Ingestion & Security (`src/collectors.py`, `src/security.py`):** Fetches candidate coverage per active competitor, enforces SSRF and `robots.txt` checks, extracts full article text where safe, parses uploaded `.pdf`, `.txt`, and `.md` files, wraps untrusted text against prompt injection, and sanitizes CSV cells.

* **Orchestration & LLM Routing (`src/graph.py`, `src/llm_client.py`, `src/prompts.py`, `src/schemas.py`):** Coordinates the LangGraph scan, validates structured LLM output, checks numeric grounding, and powers Hybrid Q&A and Daily Briefs.

* **Article indexing (`src/article_index.py`, `src/embeddings.py`):** Normalizes and hashes article text, compares near-duplicates, chunks article content, and creates embeddings for retrieval.

* **Storage & Views (`src/database.py`, `app.py`, `templates/*.html`):** Manages SQLite persistence and serves the Signal Radar, Approvals queue, Executive Briefing workspace, and Watchlist/Upload manager.

## Project Structure

```
├── app.py                  # Flask routes, CSV export, scan/seed triggers, upload & watchlist handlers
├── scripts/
│   ├── seed_db.py          # Load Aranca profile/watchlist and optionally seed or scan
│   └── rechunk_articles.py # Rebuild article chunks and embeddings
├── src/
│   ├── article_index.py    # Article text normalization, hashes, and near-duplicate checks
│   ├── collectors.py       # RSS, DDGS, safe webpage text, and PDF/TXT/MD document extraction
│   ├── config.py           # Environment configuration and logging setup
│   ├── database.py         # SQLite schema, WAL/FTS5 triggers, CRUD, and query helpers
│   ├── embeddings.py       # Sentence-transformer embeddings, cosine similarity, and RRF fusion
│   ├── graph.py            # LangGraph scan workflow, Hybrid Q&A, and Daily Brief synthesis
│   ├── llm_client.py       # LLM provider routing, retries, and fallback
│   ├── prompts.py          # System instructions and prompt builders
│   ├── schemas.py          # Pydantic models for articles, gating, extraction, and briefings
│   └── security.py         # SSRF/robots checks, URL canonicalization, prompt wrapping, CSV escaping
└── templates/
    ├── base.html
    ├── radar.html
    ├── approvals.html
    ├── briefing.html
    └── manage.html
```

## Setup & Running Locally

1. **Create a virtual environment and install dependencies:**

   ```
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   
   pip install -r requirements.txt
   ```

2. **Create a `.env` file in the project root (do not commit `.env` to Git):**

   ```
   GEMINI_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   
   PRIMARY_LLM_PROVIDER=groq
   PRIMARY_LLM_MODEL=gemini-3.1-flash-lite
   FAST_GATE_MODEL=gemini-3.1-flash-lite
   FALLBACK_LLM_MODEL=openai/gpt-oss-120b
   EMBEDDING_MODEL=all-MiniLM-L6-v2
   ```

   `PRIMARY_LLM_PROVIDER` controls routing (`groq` or `gemini`). The Gemini model variables
   select the model used for Gemini calls regardless of provider order; `FALLBACK_LLM_MODEL`
   is the Groq model name, including when Groq is primary. You can set the Gemini models to
   `gemini-3.5-flash-lite` instead if that model's quota is preferable.

3. **Initialize the database (optional for a fresh local setup):**

   ```powershell
   python -m scripts.seed_db --skip-live-aranca --seed-samples
   ```

   This loads the Aranca profile and competitor watchlist and adds sample events for trying the interface. Omit `--seed-samples` if you do not want sample data. To collect live competitor news during setup, add `--scan-baseline`; you can also start a scan later from Signal Radar.

4. **Run the Flask application:**

   ```
   python app.py
   ```

   Open `http://127.0.0.1:5000` in your browser.

## Running the tests

The test suite checks article collection and deduplication, database/index behavior,
scan progress and failure handling, LLM provider routing, and Hybrid Q&A evidence.
Most tests use mocks or local temporary databases; a live scan still needs working
provider keys, network access, and a configured watchlist.

Install `pytest` in the active virtual environment if it is not already available:

```powershell
python -m pip install pytest
python -m pytest
```

To run one test module while developing:

```powershell
python -m pytest tests/test_article_index.py
```

### Rebuilding stored article chunks

Article chunks use LlamaIndex's sentence-aware splitter. After upgrading to this
version, rebuild existing chunks and embeddings once so old and new chunking
formats are not mixed:

```powershell
python -m scripts.rechunk_articles
```

Back up `data/intel.db` before running the migration. The script prepares all new
chunks and embeddings before replacing the old chunk rows; if preparation fails,
the existing chunk index remains unchanged.

Article duplicate checks compare normalized-text hashes first, then use word-shingle
similarity for near-copies. Scores at or above `0.95` are auto-merged; scores from
`0.75` up to (but not including) `0.95` are held in the **Possible duplicate articles**
review section; lower scores remain separate. Similarity is only compared for
articles with at least 1,200 characters and a text-length ratio of at least `0.75`.
Only approved events are used as automatic duplicate references.

Article analysis runs in small LLM batches after fetching and duplicate checks. Set
`ARTICLE_ANALYSIS_BATCH_SIZE` to adjust the number of unique articles analyzed per
request (default `5`). Each result is linked by its batch index; missing results are
retried individually so one incomplete batch does not silently drop an article.

## Hosting & GitHub Sharing

* **Local / Internal Team Setup:** Ideal for running locally or on a small internal VM because it uses local SQLite storage and local sentence-transformer embeddings (`all-MiniLM-L6-v2`) with no external vector database required.

* **Railway deployment:** Railway can build the included `Dockerfile` directly. Set your LLM API keys, `PRIMARY_LLM_PROVIDER`, model settings, and a strong `FLASK_SECRET_KEY` as Railway variables—never commit `.env`. Attach a Railway volume at `/data`; the Docker image sets `DB_PATH=/data/intel.db`, so the SQLite database persists across restarts and deployments. The Aranca profile and competitor-list JSON files remain in the image under `/app/seed_data`, separate from the mounted database. On a new volume, initialize the profile and competitor watchlist once with `python -m scripts.seed_db --skip-live-aranca` (optionally add `--seed-samples` for demo data). Run this in the service shell after deployment, not at every server start. Railway supplies `PORT`; the container binds to it and runs one Gunicorn worker for SQLite safety.

* **Other cloud deployments:** Use a production WSGI server (e.g., `gunicorn app:app`), configure environment variables in the hosting dashboard, and attach persistent storage for the SQLite database and logs.

* **Testing a feature branch online:** Push the branch to GitHub and configure your hosting provider to deploy that branch as a separate preview/staging service. Keep production connected to `main`, and give the preview its own environment variables and database storage. GitHub Pages cannot run this Flask application; it hosts static files only.

* **Repository Hygiene:** Keep `.env`, `.venv/`, `*.db*`, `*.log`, and `__pycache__/` in `.gitignore`, provide a `.env.example` with placeholder keys, and include sample outputs or UI snapshots in `docs/` when sharing the repository on GitHub.

## Advantages and limitations

* **Traceable review:** Scans record run status; signals retain review status and source links; Q&A exposes the evidence passages used in its answer.
* **Safety controls:** URL fetching includes SSRF and `robots.txt` checks; untrusted article text is wrapped for prompts; extracted numbers are checked against source text.
* **Flexible retrieval:** Hybrid Q&A combines keyword and vector search, rather than relying on one retrieval method.
* **Local-first deployment:** SQLite and local sentence-transformer embeddings work well for development and small deployments. A larger multi-user service may need managed database/vector infrastructure and a job scheduler.
* **Data quality depends on inputs:** Results improve as the watchlist, collected coverage, approved signals, and reference documents grow. Sample seed events are for trying the application, not a substitute for live coverage.

### Possible future improvements

* Add watchlist deactivation while retaining historical signals.
* Add an in-app logs and scan-history viewer.
* Add administrative controls for Aranca context, scan scope, and database maintenance.