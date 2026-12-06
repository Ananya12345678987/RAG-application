"""Core RAG logic: load -> chunk -> embed -> store -> retrieve -> generate."""
import json
import os
import re
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))      # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

SUPPORTED = {".pdf", ".txt", ".md", ".docx"}


# ---------- 1. Loading ----------
def load_pages(path: Path) -> list[tuple[int | None, str]]:
    """Return a list of (page_number, text). page_number is None for non-PDFs."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if ext == ".docx":
        from docx import Document

        doc = Document(str(path))
        return [(None, "\n".join(p.text for p in doc.paragraphs))]
    if ext in {".txt", ".md"}:
        return [(None, path.read_text(encoding="utf-8", errors="ignore"))]
    raise ValueError(f"Unsupported file type: {ext}")


# ---------- 2. Chunking ----------
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks, preferring to cut at sentence/word ends."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # try to end on a sentence boundary, else a space
            cut = max(text.rfind(". ", start, end), text.rfind("? ", start, end), text.rfind("! ", start, end))
            if cut <= start + size // 2:
                cut = text.rfind(" ", start, end)
            if cut > start:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(path: Path) -> list[dict]:
    pages = load_pages(path)
    out = []
    for page, text in pages:
        for c in chunk_text(text):
            out.append({"text": c, "source": path.name, "page": page, "total_pages": len(pages)})
    return out


# ---------- 3. Embeddings ----------
class Embedder:
    """Local embeddings via fastembed (ONNX, no GPU/PyTorch needed)."""

    def __init__(self, model: str = EMBED_MODEL):
        self.model_name = model
        self._model = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        vecs = np.array(list(self._model.embed(texts)), dtype="float32")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(norms, 1e-12, None)


# ---------- 4. Vector store (numpy + JSON, persisted on disk) ----------
class VectorStore:
    def __init__(self, folder: Path = DATA_DIR / "index"):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.vec_path = self.folder / "vectors.npy"
        self.meta_path = self.folder / "meta.json"
        self.vectors = np.zeros((0, 1), dtype="float32")
        self.meta: list[dict] = []
        self._load()

    def _load(self):
        if self.vec_path.exists() and self.meta_path.exists():
            self.vectors = np.load(self.vec_path)
            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def _save(self):
        np.save(self.vec_path, self.vectors)
        self.meta_path.write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")

    def add(self, chunks: list[dict], vecs: np.ndarray):
        if not chunks:
            return
        self.vectors = vecs if len(self.meta) == 0 else np.vstack([self.vectors, vecs])
        self.meta.extend(chunks)
        self._save()

    def delete_source(self, source: str):
        keep = [i for i, m in enumerate(self.meta) if m["source"] != source]
        self.meta = [self.meta[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, 1), dtype="float32")
        self._save()

    def sources(self) -> list[dict]:
        counts: dict[str, int] = {}
        for m in self.meta:
            counts[m["source"]] = counts.get(m["source"], 0) + 1
        return [{"name": k, "chunks": v} for k, v in sorted(counts.items())]

    def search(self, qvec: np.ndarray, k: int = TOP_K, query: str = "") -> list[dict]:
        if not self.meta:
            return []
        scores = self.vectors @ qvec  # cosine similarity (vectors are normalized)
        words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
        if words:  # small keyword boost so exact words (names, USN) rank higher
            for i, m in enumerate(self.meta):
                overlap = words & set(re.findall(r"[a-z0-9]+", m["text"].lower()))
                scores[i] += 0.15 * len(overlap) / len(words)
        top = np.argsort(-scores)[:k]
        return [{**self.meta[i], "score": float(scores[i])} for i in top]


# ---------- 5. Generation ----------
PROMPT = """You are a helpful assistant that answers questions using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the uploaded documents."
If different parts of the context disagree (for example two different numbers), mention both and their pages.
Mention the source file (and page if given) in brackets, e.g. [report.pdf p.3].

Context:
{context}

{history}Question: {question}
Answer:"""


def format_context(hits: list[dict]) -> str:
    parts = []
    for h in hits:
        page = f" p.{h['page']}" if h.get("page") else ""
        parts.append(f"[{h['source']}{page}]\n{h['text']}")
    totals = {h["source"]: h["total_pages"] for h in hits if h.get("total_pages")}
    info = "".join(f"[Document info: {s} has {n} pages in total]\n\n" for s, n in totals.items())
    return info + "\n\n---\n\n".join(parts)


def format_history(history: list[dict] | None) -> str:
    history = (history or [])[-6:]  # last 3 exchanges
    if not history:
        return ""
    lines = [f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')}" for m in history]
    return "Conversation so far:\n" + "\n".join(lines) + "\n\n"


def retrieval_query(question: str, history: list[dict] | None) -> str:
    """For follow-up questions, also use the last user question to find passages."""
    last_user = next((m["content"] for m in reversed(history or []) if m.get("role") == "user"), "")
    return f"{last_user} {question}".strip()


def call_llm(prompt: str) -> str | None:
    """Call the configured LLM. Returns None if no API key is configured."""
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    model = os.getenv("LLM_MODEL")

    if provider == "gemini" and os.getenv("GEMINI_API_KEY"):
        from google import genai

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        resp = client.models.generate_content(model=model or "gemini-3.5-flash-lite", contents=prompt)
        return resp.text
    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI

        resp = OpenAI().chat.completions.create(
            model=model or "gpt-4o-mini", messages=[{"role": "user", "content": prompt}]
        )
        return resp.choices[0].message.content
    if provider == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
        import anthropic

        resp = anthropic.Anthropic().messages.create(
            model=model or "claude-haiku-5-5",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text
    return None


class RAG:
    def __init__(self, embedder: Embedder | None = None, store: VectorStore | None = None):
        self.embedder = embedder or Embedder()
        self.store = store or VectorStore()

    def ingest(self, path: Path) -> int:
        chunks = build_chunks(path)
        if not chunks:
            raise ValueError("No readable text found (scanned PDFs need OCR).")
        self.store.delete_source(path.name)  # re-upload replaces old version
        vecs = self.embedder.embed([c["text"] for c in chunks])
        self.store.add(chunks, vecs)
        return len(chunks)

    def ask(self, question: str, k: int = TOP_K, history: list[dict] | None = None) -> dict:
        qvec = self.embedder.embed([retrieval_query(question, history)])[0]
        hits = self.store.search(qvec, k, question)
        if not hits:
            return {"answer": "No documents uploaded yet.", "sources": []}
        try:
            answer = call_llm(PROMPT.format(context=format_context(hits), history=format_history(history), question=question))
        except Exception as e:  # show LLM errors in the UI instead of a 500
            return {
                "answer": f"LLM error: {type(e).__name__}: {e}",
                "sources": [
                    {"source": h["source"], "page": h.get("page"), "score": round(h["score"], 3), "text": h["text"]}
                    for h in hits
                ],
            }
        if answer is None:
            answer = (
                "(No LLM API key set, showing the most relevant passages instead.)\n\n"
                + format_context(hits)
            )
        sources = [
            {"source": h["source"], "page": h.get("page"), "score": round(h["score"], 3), "text": h["text"]}
            for h in hits
        ]
        return {"answer": answer, "sources": sources}
