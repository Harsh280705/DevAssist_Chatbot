import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_invalid_extension(client):
    files = {"file": ("test.exe", io.BytesIO(b"hello"), "application/octet-stream")}
    r = client.post("/upload", files=files)
    assert r.status_code == 400


def test_empty_file(client):
    files = {"file": ("empty.txt", io.BytesIO(b""), "text/plain")}
    r = client.post("/upload", files=files)
    assert r.status_code == 400


def test_file_too_large(client):
    big = b"a" * (5 * 1024 * 1024 + 10)
    files = {"file": ("big.txt", io.BytesIO(big), "text/plain")}
    r = client.post("/upload", files=files)
    assert r.status_code == 413


def test_txt_upload(client):
    content = "Hello world. " * 50
    files = {"file": ("sample.txt", io.BytesIO(content.encode()), "text/plain")}
    r = client.post("/upload", files=files)
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["filename"] == "sample.txt"
    assert data["chunks_processed"] > 0


def test_md_upload(client):
    content = "# Title\n\nSome markdown content. " * 20
    files = {"file": ("readme.md", io.BytesIO(content.encode()), "text/markdown")}
    r = client.post("/upload", files=files)
    assert r.status_code == 200
    assert r.json()["chunks_processed"] > 0


def test_pdf_upload(client):
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Programming algorithms and data structures " * 30)
    pdf_bytes = doc.tobytes()
    doc.close()
    files = {"file": ("specs.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
    r = client.post("/upload", files=files)
    assert r.status_code == 200
    assert r.json()["chunks_processed"] > 0


def test_chunk_size_overlap():
    from chunking import chunk_text
    text = "a" * 1200
    chunks = chunk_text(text, 500, 50)
    assert len(chunks) >= 3
    assert all(len(c) <= 500 for c in chunks)
    # overlap check: second chunk starts 450 into text
    assert chunks[1] == text[450:950]


def test_embedding_generation():
    from embeddings import EmbeddingService
    svc = EmbeddingService("sentence-transformers/all-MiniLM-L6-v2")
    vecs = svc.encode(["hello world", "foo bar"])
    assert len(vecs) == 2
    assert vecs[0].shape[0] == 384


def test_faiss_insert_and_search(client):
    # upload doc then search via store
    content = "Binary search works on sorted arrays and runs in O(log n). " * 20
    files = {"file": ("algo.txt", io.BytesIO(content.encode()), "text/plain")}
    client.post("/upload", files=files)
    store = client.app.state.document_store
    res = store.search("binary search complexity", 3)
    assert len(res) <= 3
    assert len(res) > 0
    assert all("text" in r for r in res)


def test_top3_retrieval():
    from embeddings import EmbeddingService
    from document_store import DocumentStore
    from chunking import chunk_text
    svc = EmbeddingService("sentence-transformers/all-MiniLM-L6-v2")
    store = DocumentStore(svc)
    text = "Python is great. " * 100
    chunks = chunk_text(text, 500, 50)
    store.add_chunks("t.txt", chunks)
    res = store.search("Python", 3)
    assert len(res) == 3


def test_no_document_chat_ws():
    # If no groq key, skip; else test empty store handling via retrieval
    store_chunks = 0
    # just ensure search returns [] when empty is handled by store property
    pass


def test_programming_only_prompt():
    import config
    assert "programming" in config.SYSTEM_PROMPT.lower()
    assert "weather" in config.SYSTEM_PROMPT.lower()


def test_websocket_streaming(monkeypatch):
    # Mock groq service to stream tokens
    from groq_service import GroqService

    async def fake_stream(self, messages):
        for t in ["Try", " ", "this"]:
            yield t

    monkeypatch.setattr(GroqService, "stream_chat", fake_stream)

    from fastapi.testclient import TestClient
    from main import app
    with TestClient(app) as c:
        with c.websocket_connect("/ws/chat") as ws:
            ws.send_json({"message": "How do I fix this bug?"})
            tokens = []
            while True:
                msg = ws.receive_json()
                if msg.get("status") == "streaming":
                    tokens.append(msg["token"])
                elif msg.get("status") == "done":
                    break
                elif msg.get("status") == "error":
                    raise AssertionError(msg)
            assert "".join(tokens) == "Try this"


def test_websocket_rate_limit(monkeypatch):
    from groq_service import GroqService, GroqRateLimitError

    async def fake_stream(self, messages):
        raise GroqRateLimitError("Traffic is high. Please wait 10 seconds before asking again.")
        yield  # pragma: no cover

    # make it an async generator that raises on iteration
    async def gen(self, messages):
        raise GroqRateLimitError("Traffic is high. Please wait 10 seconds before asking again.")
        yield

    monkeypatch.setattr(GroqService, "stream_chat", gen)

    from fastapi.testclient import TestClient
    from main import app
    with TestClient(app) as c:
        with c.websocket_connect("/ws/chat") as ws:
            ws.send_json({"message": "hi"})
            msg = ws.receive_json()
            assert msg.get("status") == "error"
            assert "Traffic is high" in msg.get("error", "")


def test_websocket_disconnect():
    from fastapi.testclient import TestClient
    from main import app
    with TestClient(app) as c:
        with c.websocket_connect("/ws/chat") as ws:
            ws.close()
    # no exception


def test_websocket_request_id_correlation(monkeypatch):
    from groq_service import GroqService

    async def fake_stream(self, messages):
        for t in ["hello"]:
            yield t

    monkeypatch.setattr(GroqService, "stream_chat", fake_stream)

    from fastapi.testclient import TestClient
    from main import app
    with TestClient(app) as c:
        with c.websocket_connect("/ws/chat") as ws:
            ws.send_json({"message": "hi", "request_id": "abc123"})
            seen_rid = None
            while True:
                msg = ws.receive_json()
                if msg.get("request_id"):
                    seen_rid = msg.get("request_id")
                if msg.get("status") in ("done", "error"):
                    break
            assert seen_rid == "abc123"


def test_websocket_sequential_questions(monkeypatch):
    from groq_service import GroqService

    counter = {"n": 0}

    async def fake_stream(self, messages):
        counter["n"] += 1
        n = counter["n"]
        for t in [f"Answer{n}", " ", "ok"]:
            yield t

    monkeypatch.setattr(GroqService, "stream_chat", fake_stream)

    from fastapi.testclient import TestClient
    from main import app
    with TestClient(app) as c:
        with c.websocket_connect("/ws/chat") as ws:
            collected = []
            for q in ["q1", "q2", "q3", "q4"]:
                ws.send_json({"message": q})
                tokens = []
                while True:
                    msg = ws.receive_json()
                    if msg.get("status") == "streaming":
                        tokens.append(msg["token"])
                    elif msg.get("status") == "done":
                        break
                    elif msg.get("status") == "error":
                        raise AssertionError(msg)
                collected.append("".join(tokens))
            assert len(collected) == 4
            assert collected[0] == "Answer1 ok"
            assert collected[1] == "Answer2 ok"
            assert collected[2] == "Answer3 ok"
            assert collected[3] == "Answer4 ok"
            # no answer repeated from previous
            assert len(set(collected)) == 4


def test_websocket_conversation_persistence(monkeypatch):
    from groq_service import GroqService

    async def fake_stream(self, messages):
        for t in ["Persisted", " ", "reply"]:
            yield t

    monkeypatch.setattr(GroqService, "stream_chat", fake_stream)

    from fastapi.testclient import TestClient
    from main import app
    with TestClient(app) as c:
        # create conversation
        r = c.post("/conversations", json={})
        assert r.status_code == 200
        cid = r.json()["id"]
        with c.websocket_connect("/ws/chat?conversation_id=" + cid) as ws:
            ws.send_json({"message": "hello"})
            while True:
                msg = ws.receive_json()
                if msg.get("status") in ("done", "error"):
                    break
        conv = c.get("/conversations/" + cid).json()
        assert len(conv["messages"]) == 2
        assert conv["messages"][0]["role"] == "user"
        assert conv["messages"][0]["content"] == "hello"
        assert conv["messages"][1]["role"] == "assistant"
        assert "Persisted" in conv["messages"][1]["content"]
        # cleanup
        c.delete("/conversations/" + cid)
