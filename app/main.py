import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from app import rag  # noqa: E402

app = FastAPI(title="RAG Document Q&A")
engine = rag.RAG()

import os  # noqa: E402

print(f"[config] provider={os.getenv('LLM_PROVIDER')} key_set={bool(os.getenv('GEMINI_API_KEY'))} model={os.getenv('LLM_MODEL')}")

UPLOAD_DIR = rag.DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path(__file__).parent.parent / "static"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))

class Question(BaseModel):
    question: str
    k: int = rag.TOP_K


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name  # strip any path parts
    if Path(name).suffix.lower() not in rag.SUPPORTED:
        raise HTTPException(400, f"Supported types: {', '.join(sorted(rag.SUPPORTED))}")
    dest = UPLOAD_DIR / name
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB).")
    dest.write_bytes(data)
    try:
        n = engine.ingest(dest)
    except ValueError as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, str(e))
    return {"file": name, "chunks": n}


@app.post("/api/ask")
def ask(q: Question):
    if not q.question.strip():
        raise HTTPException(400, "Question is empty.")
    return engine.ask(q.question.strip(), q.k)


@app.get("/api/documents")
def documents():
    return engine.store.sources()


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    name = Path(name).name
    engine.store.delete_source(name)
    (UPLOAD_DIR / name).unlink(missing_ok=True)
    return {"deleted": name}


@app.get("/api/health")
def health():
    return {"status": "ok", "documents": len(engine.store.sources())}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
