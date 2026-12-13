# ReportLens AI

ReportLens AI is a multi-document conversational Question-Answering and Retrieval-Augmented Generation (RAG) web application for analyzing corporate annual reports and tabular CSV datasets, built with **Streamlit**, **SQLite FTS5**, **PyMuPDF**, **pdfplumber**, and the **Groq API**.

## Architecture Highlights

- **Lexical Full-Text Search (SQLite FTS5):** Fast, low-memory startup with `unicode61` tokenization—no runtime embedding model or vector database required.
- **Two-Tier Isolated Storage:**
  - **Permanent Tier (Read-Only):** Bundled SQLite index (`data/permanent_index.db`) opened strictly in read-only mode.
  - **Private Session Tier (In-Memory):** Purely ephemeral `:memory:` SQLite FTS5 database isolated per browser session.
- **Deterministic-First, LLM-Fallback:** Answers document inventories, calendar-year guards, consolidated P&L summaries, two-year comparisons, constant-currency lookups, and segment rankings directly in Python before falling back to grounded Groq generation (`openai/gpt-oss-20b` at temperature `0`).
- **Strict Company Isolation & Safety Gates:** Prevents blending figures across companies, normalizes and enforces `[S#]` citations, blocks contradictory fiscal labels, and withholds unsupported future-year projections.

## Local Setup

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   pip install -r requirements-dev.txt
   ```
2. Configure your Groq API key via `.streamlit/secrets.toml` (copied from `.streamlit/secrets.toml.example`) or `.env` (copied from `.env.example`):
   ```toml
   GROQ_API_KEY = "gsk_..."
   GROQ_MODEL = "openai/gpt-oss-20b"
   ```
3. *(Optional)* Build the permanent index from local TCS annual report PDFs placed in `data/pdfs/`:
   ```bash
   python scripts/build_permanent_index.py
   ```
4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (`.gitignore` already excludes `.env`, `.streamlit/secrets.toml`, raw PDFs, and private evaluation outputs).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) and click **Create app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings** → choose Python 3.13 and paste your production secrets into **Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_..."
   GROQ_MODEL = "openai/gpt-oss-20b"
   ```
5. Click **Deploy**. Server upload limits (`maxUploadSize = 20`, `maxMessageSize = 100`) are preconfigured in `.streamlit/config.toml`.

## Verification, Testing & Evaluation

```bash
# Offline pytest suite (18 modules, synthetic PDFs/CSVs, mocked LLM)
pytest -v

# Offline backend verification (14 assertions, latency benchmark, tracemalloc)
python scripts/verify_backend.py

# Deployment preflight readiness check
python scripts/preflight_deploy.py
```
