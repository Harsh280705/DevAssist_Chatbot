import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from conversations import ConversationStore
from documents import DocumentRegistry
from document_store import DocumentStore


class FakeEmbeddingService:
    dimension = 2

    def encode(self, texts):
        return np.asarray(
            [[float(len(text)), float(sum(map(ord, text)) % 101)] for text in texts],
            dtype=np.float32,
        )


def test_conversation_json_migration_and_sqlite_restart(tmp_path):
    legacy_path = tmp_path / "conversations.json"
    legacy_path.write_text(
        json.dumps(
            [
                {
                    "id": "existing-conversation",
                    "title": "Original title",
                    "pinned": False,
                    "created_at": 100.0,
                    "updated_at": 110.0,
                    "messages": [
                        {"role": "user", "content": "first", "created_at": 101.0},
                        {"role": "assistant", "content": "second", "created_at": 102.0},
                    ],
                },
                {
                    "id": "conversation-to-delete",
                    "title": "Delete me",
                    "pinned": False,
                    "created_at": 120.0,
                    "updated_at": 120.0,
                    "messages": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    database_path = tmp_path / "devassist.sqlite3"

    store = ConversationStore(legacy_path, db_path=database_path)
    conversation = store.get("existing-conversation")
    assert [message["content"] for message in conversation["messages"]] == ["first", "second"]
    assert [message["created_at"] for message in conversation["messages"]] == [101.0, 102.0]
    assert all(message["id"] for message in conversation["messages"])

    store.update("existing-conversation", title="Renamed", pinned=True)
    store.add_message("existing-conversation", "user", "third", created_at=130.0)
    store.delete("conversation-to-delete")
    store.create("New independent conversation")

    legacy_data = json.loads(legacy_path.read_text(encoding="utf-8"))
    legacy_data[0]["messages"].append(
        {"role": "assistant", "content": "late legacy response", "created_at": 140.0}
    )
    legacy_data[0]["updated_at"] = 140.0
    legacy_data.append(
        {
            "id": "late-legacy-conversation",
            "title": "Saved by the previous backend",
            "pinned": False,
            "created_at": 150.0,
            "updated_at": 150.0,
            "messages": [],
        }
    )
    legacy_path.write_text(json.dumps(legacy_data), encoding="utf-8")

    reopened = ConversationStore(legacy_path, db_path=database_path)
    restored = reopened.get("existing-conversation")
    assert restored["title"] == "Renamed"
    assert restored["pinned"] is True
    assert [message["content"] for message in restored["messages"]] == [
        "first",
        "second",
        "third",
        "late legacy response",
    ]
    assert restored["messages"][2]["created_at"] == 130.0
    assert reopened.get("conversation-to-delete") is None
    assert reopened.get("late-legacy-conversation") is not None
    assert len(reopened.list()) == 3
    assert legacy_path.exists()


def test_document_and_faiss_persist_and_restore(tmp_path):
    database_path = tmp_path / "devassist.sqlite3"
    registry = DocumentRegistry(tmp_path, db_path=database_path)
    source = b"Persisted source content for document retrieval."
    document = registry.create("notes.txt", source)
    assert Path(document["path"]).read_bytes() == source

    chunks = ["persisted document content", "retrieval from stored vectors"]
    service = FakeEmbeddingService()
    index_path = tmp_path / "faiss.index"
    metadata_path = tmp_path / "faiss_meta.json"
    store = DocumentStore(service, index_path, metadata_path)
    store.add_chunks(document["name"], chunks, document_id=document["id"])
    registry.update_status(document["id"], "ready", len(chunks))

    restored_registry = DocumentRegistry(tmp_path, db_path=database_path)
    restored_document = restored_registry.list()[0]
    assert restored_document["id"] == document["id"]
    assert restored_document["uploaded_at"] == document["uploaded_at"]
    assert restored_document["status"] == "ready"

    restored_store = DocumentStore(service, index_path, metadata_path)
    assert restored_store.total_chunks == 2
    assert restored_store.search("persisted document", 1)[0]["document_id"] == document["id"]

    rebuilt_store = DocumentStore(service, index_path, metadata_path)
    rebuilt_store.rebuild(
        [(document["id"], document["name"], chunks)]
    )
    reloaded_store = DocumentStore(service, index_path, metadata_path)
    assert reloaded_store.total_chunks == 2
    assert reloaded_store.search("stored vectors", 1)[0]["document_id"] == document["id"]


def test_upload_endpoint_persists_all_formats_and_recovers_index(tmp_path):
    from fastapi.testclient import TestClient
    import pymupdf

    from documents import DocumentRegistry
    from main import app, restore_document_index

    database_path = tmp_path / "devassist.sqlite3"
    index_path = tmp_path / "faiss.index"
    metadata_path = tmp_path / "faiss_meta.json"
    registry = DocumentRegistry(tmp_path, db_path=database_path)
    service = FakeEmbeddingService()

    with TestClient(app) as client:
        app.state.document_registry = registry
        app.state.document_store = DocumentStore(service, index_path, metadata_path)
        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "A persisted PDF about document indexing and retrieval.")
        pdf_bytes = pdf.tobytes()
        pdf.close()
        uploads = [
            ("guide.txt", ("Durable indexing and retrieval from TXT. " * 12).encode(), "text/plain"),
            ("guide.md", ("# Durable retrieval\n\n" + "Stored Markdown content. " * 12).encode(), "text/markdown"),
            ("guide.pdf", pdf_bytes, "application/pdf"),
        ]
        document_ids = []
        for filename, content, media_type in uploads:
            response = client.post(
                "/upload", files={"file": (filename, content, media_type)}
            )
            assert response.status_code == 200
            document_ids.append(response.json()["document_id"])

        listed = client.get("/documents").json()["documents"]
        assert {document["id"] for document in listed} == set(document_ids)
        assert {document["name"] for document in listed} == {
            "guide.txt",
            "guide.md",
            "guide.pdf",
        }
        assert all(document["status"] == "ready" for document in listed)
        assert all(document["chunks"] > 0 for document in listed)
        assert all(Path(registry.get(document_id)["path"]).is_file() for document_id in document_ids)
        duplicate = client.post(
            "/upload",
            files={"file": (uploads[0][0], uploads[0][1], uploads[0][2])},
        )
        assert duplicate.json()["document_id"] == document_ids[0]
        assert len(client.get("/documents").json()["documents"]) == 3

        index_path.unlink()
        metadata_path.unlink()
        recovered = DocumentStore(service, index_path, metadata_path)
        restore_document_index(registry, recovered)
        assert set(recovered.indexed_chunk_counts()) == set(document_ids)
        app.state.document_registry = DocumentRegistry(tmp_path, db_path=database_path)
        app.state.document_store = recovered
        after_restart = client.get("/documents").json()["documents"]
        assert {document["id"] for document in after_restart} == set(document_ids)
        assert all(document["status"] == "ready" for document in after_restart)


def test_five_websocket_turns_survive_backend_reopen(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from conversations import ConversationStore
    from groq_service import GroqService
    from main import app

    async def fake_stream(self, messages):
        yield "saved response"

    monkeypatch.setattr(GroqService, "stream_chat", fake_stream)
    conversation_path = tmp_path / "conversations.json"
    database_path = tmp_path / "devassist.sqlite3"

    with TestClient(app) as client:
        app.state.conversation_store = ConversationStore(
            conversation_path, db_path=database_path
        )
        conversation = client.post("/conversations", json={}).json()
        conversation_id = conversation["id"]
        with client.websocket_connect(f"/ws/chat?conversation_id={conversation_id}") as ws:
            for number in range(1, 6):
                ws.send_json({"message": f"question {number}"})
                while True:
                    event = ws.receive_json()
                    if event.get("status") in ("done", "error"):
                        assert event["status"] == "done"
                        break

        updated = client.put(
            f"/conversations/{conversation_id}",
            json={"title": "Five saved turns", "pinned": True},
        ).json()
        assert updated["title"] == "Five saved turns"
        assert updated["pinned"] is True

    reopened = ConversationStore(conversation_path, db_path=database_path)
    restored = reopened.get(conversation_id)
    assert [message["role"] for message in restored["messages"]] == [
        role for _ in range(5) for role in ("user", "assistant")
    ]
    assert [message["content"] for message in restored["messages"]] == [
        content
        for number in range(1, 6)
        for content in (f"question {number}", "saved response")
    ]
    timestamps = [message["created_at"] for message in restored["messages"]]
    assert timestamps == sorted(timestamps)
    assert restored["title"] == "Five saved turns"
    assert restored["pinned"] is True
