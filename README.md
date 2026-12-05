# RAG Document Q&A

A Retrieval-Augmented Generation (RAG) app: upload documents (PDF, DOCX, TXT, MD), then ask questions and get answers grounded in those documents, with the source passages shown.

## How it works

```
Upload -> extract text -> split into chunks -> embed (local model) -> store vectors
Question -> embed -> cosine search top-k chunks -> prompt LLM with chunks -> answer + sources
```

- **Backend:** FastAPI (`app/main.py`)
- **RAG pipeline:** `app/rag.py` (loading, chunking, embeddings, vector store, generation)
- **Embeddings:** local `BAAI/bge-small-en-v1.5` via fastembed (free, no API key; downloaded on first use)
- **Vector store:** NumPy + JSON saved in `data/index/` (no database to install)
- **LLM:** Gemini (free tier), OpenAI, or Anthropic, your choice
- **UI:** single-page app in `static/index.html`

If no API key is set, the app still works and returns the most relevant passages instead of a generated answer.

## Setup (Windows PowerShell)

```powershell
git clone <your-repo-url>
cd <repo-folder>
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and add your API key (for Gemini, get a free key at https://aistudio.google.com/apikey).

## Run

```powershell
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000, upload a document, and start asking questions.

## Test

```powershell
python -m pytest -q
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/upload` | Upload and index a file (multipart `file`) |
| POST | `/api/ask` | `{"question": "...", "k": 4}` returns answer and sources |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents/{name}` | Remove a document |

## Configuration

See `.env.example`. Useful knobs: `LLM_PROVIDER`, `LLM_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`.

## Limitations / ideas to extend

- Scanned (image-only) PDFs need OCR before they can be indexed.
- NumPy search is fine for thousands of chunks; swap in FAISS or Chroma for much larger collections.
- Ideas: chat history, streaming answers, reranking, per-user document collections.
