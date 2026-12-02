import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class ConversationStore:
    def __init__(self, path, db_path=None):
        self.path = Path(path)
        self.db_path = Path(db_path) if db_path else self.path.with_name("devassist.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self):
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(conversation_id, position)
                )"""
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS persistence_migrations (name TEXT PRIMARY KEY, completed_at REAL NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS conversation_tombstones (id TEXT PRIMARY KEY, deleted_at REAL NOT NULL)"
            )
            migrated = connection.execute(
                "SELECT 1 FROM persistence_migrations WHERE name = ?",
                ("conversations_json_v1",),
            ).fetchone()
            legacy = []
            if self.path.exists():
                try:
                    legacy = json.loads(self.path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise RuntimeError(f"Could not safely migrate {self.path}") from exc
                if not isinstance(legacy, list):
                    raise RuntimeError(f"Conversation data in {self.path} is not a list")
            for conversation in legacy:
                if not isinstance(conversation, dict) or not conversation.get("id"):
                    raise RuntimeError(f"Invalid conversation record in {self.path}")
                conversation_id = str(conversation["id"])
                if connection.execute(
                    "SELECT 1 FROM conversation_tombstones WHERE id = ?", (conversation_id,)
                ).fetchone():
                    continue
                created_at = float(conversation.get("created_at", time.time()))
                updated_at = float(conversation.get("updated_at", created_at))
                connection.execute(
                    """INSERT OR IGNORE INTO conversations
                       (id, title, pinned, created_at, updated_at) VALUES (?, ?, ?, ?, ?)""",
                    (
                        conversation_id,
                        str(conversation.get("title") or "New chat"),
                        int(bool(conversation.get("pinned", False))),
                        created_at,
                        updated_at,
                    ),
                )
                existing = connection.execute(
                    "SELECT title, pinned, updated_at FROM conversations WHERE id = ?",
                    (conversation_id,),
                ).fetchone()
                if existing and updated_at > existing["updated_at"]:
                    connection.execute(
                        "UPDATE conversations SET title = ?, pinned = ?, updated_at = ? WHERE id = ?",
                        (
                            str(conversation.get("title") or "New chat"),
                            int(bool(conversation.get("pinned", False))),
                            updated_at,
                            conversation_id,
                        ),
                    )

                messages = connection.execute(
                    "SELECT role, content, created_at FROM messages WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchall()
                known_messages = {
                    (message["role"], message["content"], message["created_at"])
                    for message in messages
                }
                next_position = connection.execute(
                    "SELECT COALESCE(MAX(position), -1) + 1 FROM messages WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()[0]
                for message in conversation.get("messages", []):
                    if not isinstance(message, dict):
                        raise RuntimeError(f"Invalid message in conversation {conversation_id}")
                    role = str(message.get("role") or "user")
                    content = str(message.get("content") or "")
                    timestamp = float(message.get("created_at", updated_at))
                    signature = (role, content, timestamp)
                    if signature in known_messages:
                        continue
                    connection.execute(
                        """INSERT INTO messages
                           (id, conversation_id, position, role, content, created_at)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            str(message.get("id") or uuid.uuid4().hex),
                            conversation_id,
                            next_position,
                            role,
                            content,
                            timestamp,
                        ),
                    )
                    known_messages.add(signature)
                    next_position += 1
            if not migrated:
                connection.execute(
                    "INSERT INTO persistence_migrations (name, completed_at) VALUES (?, ?)",
                    ("conversations_json_v1", time.time()),
                )

    @staticmethod
    def _conversation(connection, conversation_id):
        row = connection.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
        if not row:
            return None
        messages = connection.execute(
            "SELECT id, role, content, created_at FROM messages "
            "WHERE conversation_id = ? ORDER BY position",
            (conversation_id,),
        ).fetchall()
        return {
            "id": row["id"],
            "title": row["title"],
            "pinned": bool(row["pinned"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": [dict(message) for message in messages],
        }

    def list(self, search=None):
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT c.*, COUNT(m.id) AS message_count,
                          (SELECT content FROM messages WHERE conversation_id = c.id
                           ORDER BY position DESC LIMIT 1) AS preview
                   FROM conversations c LEFT JOIN messages m ON m.conversation_id = c.id
                   GROUP BY c.id ORDER BY c.pinned DESC, c.updated_at DESC"""
            ).fetchall()
            items = [dict(row) for row in rows]
            if search:
                query = search.lower().strip()
                if query:
                    items = [
                        item
                        for item in items
                        if query in item["title"].lower()
                        or connection.execute(
                            "SELECT 1 FROM messages WHERE conversation_id = ? AND lower(content) LIKE ? LIMIT 1",
                            (item["id"], f"%{query}%"),
                        ).fetchone()
                    ]
            return [
                {
                    "id": item["id"],
                    "title": item["title"],
                    "pinned": bool(item["pinned"]),
                    "created_at": item["created_at"],
                    "updated_at": item["updated_at"],
                    "message_count": item["message_count"],
                    "preview": (item["preview"] or "")[:90],
                }
                for item in items
            ]

    def create(self, title=None):
        conversation_id = uuid.uuid4().hex
        now = time.time()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO conversations (id, title, pinned, created_at, updated_at) VALUES (?, ?, 0, ?, ?)",
                (conversation_id, title or "New chat", now, now),
            )
            return self._conversation(connection, conversation_id)

    def get(self, conversation_id):
        with self._connect() as connection:
            return self._conversation(connection, conversation_id)

    def update(self, conversation_id, title=None, pinned=None):
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if not row:
                return None
            new_title = title if title is not None else row["title"]
            new_pinned = bool(pinned) if pinned is not None else bool(row["pinned"])
            connection.execute(
                "UPDATE conversations SET title = ?, pinned = ?, updated_at = ? WHERE id = ?",
                (new_title, int(new_pinned), time.time(), conversation_id),
            )
            return self._conversation(connection, conversation_id)

    def delete(self, conversation_id):
        with self._connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if not exists:
                return False
            connection.execute(
                "INSERT OR REPLACE INTO conversation_tombstones (id, deleted_at) VALUES (?, ?)",
                (conversation_id, time.time()),
            )
            connection.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return True

    def add_message(self, conversation_id, role, content, created_at=None):
        with self.lock, self._connect() as connection:
            row = connection.execute(
                "SELECT title FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if not row:
                return None
            position = connection.execute(
                "SELECT COALESCE(MAX(position), -1) + 1 FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()[0]
            timestamp = created_at if created_at is not None else time.time()
            connection.execute(
                """INSERT INTO messages (id, conversation_id, position, role, content, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (uuid.uuid4().hex, conversation_id, position, role, content, timestamp),
            )
            title = row["title"]
            if title == "New chat" and role == "user" and position == 0:
                title = content[:48] + ("…" if len(content) > 48 else "")
            connection.execute(
                "UPDATE conversations SET title = ?, updated_at = MAX(updated_at, ?) WHERE id = ?",
                (title, timestamp, conversation_id),
            )
            return self._conversation(connection, conversation_id)
