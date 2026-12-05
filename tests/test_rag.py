"""Tests use a fake embedder (hashed bag-of-words) so no model download is needed."""
import re
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import rag


class FakeEmbedder:
    DIM = 256

    def embed(self, texts):
        out = np.zeros((len(texts), self.DIM), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % self.DIM] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(norms, 1e-12, None)


def test_chunking_overlap_and_size():
    text = "Sentence number one. " * 200
    chunks = rag.chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)


def test_chunking_empty():
    assert rag.chunk_text("   ") == []


def test_retrieval_finds_right_document(tmp_path):
    engine = rag.RAG(FakeEmbedder(), rag.VectorStore(tmp_path / "idx"))
    a = tmp_path / "space.txt"
    a.write_text("The Hubble telescope orbits Earth and captures images of distant galaxies and nebulae.")
    b = tmp_path / "cooking.txt"
    b.write_text("To bake sourdough bread you need flour, water, salt and an active starter culture.")
    engine.ingest(a)
    engine.ingest(b)
    res = engine.ask("how do I bake bread with a starter?")
    assert res["sources"][0]["source"] == "cooking.txt"
    assert "No LLM API key" in res["answer"]  # fallback mode when no key


def test_reupload_replaces_and_delete(tmp_path):
    store = rag.VectorStore(tmp_path / "idx")
    engine = rag.RAG(FakeEmbedder(), store)
    f = tmp_path / "doc.txt"
    f.write_text("alpha beta gamma")
    engine.ingest(f)
    engine.ingest(f)
    assert store.sources() == [{"name": "doc.txt", "chunks": 1}]
    store.delete_source("doc.txt")
    assert store.sources() == []


def test_store_persists(tmp_path):
    engine = rag.RAG(FakeEmbedder(), rag.VectorStore(tmp_path / "idx"))
    f = tmp_path / "doc.txt"
    f.write_text("persistent knowledge about pandas")
    engine.ingest(f)
    reloaded = rag.VectorStore(tmp_path / "idx")
    assert reloaded.sources() == [{"name": "doc.txt", "chunks": 1}]


def test_api_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    from app import main

    main.engine = rag.RAG(FakeEmbedder(), rag.VectorStore(tmp_path / "idx"))
    main.UPLOAD_DIR = tmp_path
    client = TestClient(main.app)

    r = client.post("/api/upload", files={"file": ("notes.txt", b"The capital of France is Paris.")})
    assert r.status_code == 200 and r.json()["chunks"] == 1
    assert client.post("/api/upload", files={"file": ("x.exe", b"nope")}).status_code == 400

    r = client.post("/api/ask", json={"question": "What is the capital of France?"})
    assert r.status_code == 200
    assert r.json()["sources"][0]["source"] == "notes.txt"

    assert client.get("/api/documents").json()[0]["name"] == "notes.txt"
    assert client.get("/").status_code == 200
    client.delete("/api/documents/notes.txt")
    assert client.get("/api/documents").json() == []
