from fastapi.testclient import TestClient
from test_rag import FakeEmbedder

from app import rag


def make_client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    from app import main

    monkeypatch.setattr(main, "engine", rag.RAG(FakeEmbedder(), rag.VectorStore(tmp_path / "idx")))
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(main, "APP_PASSWORD", None)
    return main, TestClient(main.app)


def test_health(tmp_path, monkeypatch):
    _, client = make_client(tmp_path, monkeypatch)
    assert client.get("/api/health").json() == {"status": "ok", "documents": 0}


def test_upload_too_large(tmp_path, monkeypatch):
    main, client = make_client(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 0)
    r = client.post("/api/upload", files={"file": ("big.txt", b"x")})
    assert r.status_code == 413


def test_password_protection(tmp_path, monkeypatch):
    main, client = make_client(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "APP_PASSWORD", "secret")
    assert client.get("/api/health").status_code == 401
    assert client.get("/api/health", auth=("me", "wrong")).status_code == 401
    assert client.get("/api/health", auth=("me", "secret")).status_code == 200


def test_followup_uses_history(tmp_path):
    engine = rag.RAG(FakeEmbedder(), rag.VectorStore(tmp_path / "idx"))
    space = tmp_path / "space.txt"
    space.write_text("The Hubble telescope orbits Earth and photographs distant galaxies.")
    food = tmp_path / "food.txt"
    food.write_text("Sourdough needs flour, water, salt and a living starter culture.")
    engine.ingest(space)
    engine.ingest(food)
    history = [
        {"role": "user", "content": "Tell me about the Hubble telescope"},
        {"role": "assistant", "content": "It is a space telescope."},
    ]
    res = engine.ask("what does it orbit", history=history)
    assert res["sources"][0]["source"] == "space.txt"


def test_format_history():
    assert rag.format_history(None) == ""
    out = rag.format_history([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    assert out.startswith("Conversation so far:") and "User: hi" in out and "Assistant: hello" in out
    many = [{"role": "user", "content": str(i)} for i in range(20)]
    assert rag.format_history(many).count("User:") == 6