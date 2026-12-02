import json
import logging
import threading
from pathlib import Path

import faiss


logger = logging.getLogger(__name__)


class DocumentStore:
    def __init__(self, embedding_service, index_path=None, meta_path=None):
        self.embedding_service = embedding_service
        self.dimension = embedding_service.dimension
        self.index_path = Path(index_path) if index_path else None
        self.meta_path = Path(meta_path) if meta_path else None
        self.index = faiss.IndexFlatL2(self.dimension)
        self.metadata = []
        self.lock = threading.Lock()
        self.needs_rebuild = False
        self._load()

    def _load(self):
        index_exists = self.index_path is not None and self.index_path.exists()
        metadata_exists = self.meta_path is not None and self.meta_path.exists()
        if not index_exists and not metadata_exists:
            return
        metadata = []
        if metadata_exists:
            try:
                metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if not isinstance(metadata, list) or any(
                    not isinstance(item, dict) for item in metadata
                ):
                    raise ValueError("FAISS metadata contains an invalid entry")
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                logger.warning("Could not load persisted FAISS metadata: %s", exc)
                metadata = []
        try:
            if not index_exists or not metadata_exists:
                raise ValueError("FAISS index and metadata are incomplete")
            index = faiss.read_index(str(self.index_path))
            if index.d != self.dimension or index.ntotal != len(metadata):
                raise ValueError("FAISS index and metadata do not match")
            self.index = index
            self.metadata = metadata
        except (OSError, ValueError, RuntimeError) as exc:
            self.metadata = metadata
            self.needs_rebuild = True
            logger.warning("Could not load persisted FAISS data; recovery is required: %s", exc)

    def _save(self, index=None, metadata=None):
        target_index = index if index is not None else self.index
        target_metadata = metadata if metadata is not None else self.metadata
        if self.index_path is not None:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_index = self.index_path.with_name(self.index_path.name + ".tmp")
            faiss.write_index(target_index, str(temporary_index))
            temporary_index.replace(self.index_path)
        if self.meta_path is not None:
            self.meta_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_meta = self.meta_path.with_name(self.meta_path.name + ".tmp")
            temporary_meta.write_text(
                json.dumps(target_metadata, ensure_ascii=False), encoding="utf-8"
            )
            temporary_meta.replace(self.meta_path)

    @property
    def total_chunks(self):
        return self.index.ntotal

    def indexed_chunk_counts(self):
        counts = {}
        for item in self.metadata:
            document_id = item.get("document_id")
            if document_id:
                counts[document_id] = counts.get(document_id, 0) + 1
        return counts

    def associate_legacy_metadata(self, documents):
        ids_by_name = {}
        for document in documents:
            ids_by_name.setdefault(document["name"], []).append(document["id"])
        changed = False
        for item in self.metadata:
            if not item.get("document_id"):
                candidates = ids_by_name.get(item.get("filename"), [])
                item["document_id"] = candidates[0] if candidates else "legacy-" + item.get("filename", "")
                changed = True
        if changed:
            self._save()

    def add_chunks(self, filename, chunks, document_id=None):
        if not chunks:
            return 0
        vectors = self.embedding_service.encode(chunks)
        with self.lock:
            new_index = faiss.clone_index(self.index)
            new_metadata = list(self.metadata)
            new_index.add(vectors)
            stable_document_id = document_id or "standalone-" + filename
            for chunk_id, chunk in enumerate(chunks):
                new_metadata.append(
                    {
                        "document_id": stable_document_id,
                        "filename": filename,
                        "chunk_id": chunk_id,
                        "text": chunk,
                    }
                )
            self._save(new_index, new_metadata)
            self.index = new_index
            self.metadata = new_metadata
            self.needs_rebuild = False
        return len(chunks)

    def rebuild(self, documents):
        rebuilt_index = faiss.IndexFlatL2(self.dimension)
        rebuilt_metadata = []
        for document_id, filename, chunks in documents:
            if not chunks:
                continue
            vectors = self.embedding_service.encode(chunks)
            rebuilt_index.add(vectors)
            rebuilt_metadata.extend(
                {
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_id": chunk_id,
                    "text": chunk,
                }
                for chunk_id, chunk in enumerate(chunks)
            )
        with self.lock:
            self._save(rebuilt_index, rebuilt_metadata)
            self.index = rebuilt_index
            self.metadata = rebuilt_metadata
            self.needs_rebuild = False

    def search(self, query, k=3):
        with self.lock:
            if self.index.ntotal == 0:
                return []
            query_vector = self.embedding_service.encode([query])
            result_count = min(k, self.index.ntotal)
            _, indices = self.index.search(query_vector, result_count)
            return [
                self.metadata[index]
                for index in indices[0]
                if 0 <= index < len(self.metadata)
            ]

    def clear(self):
        with self.lock:
            empty_index = faiss.IndexFlatL2(self.dimension)
            self._save(empty_index, [])
            self.index = empty_index
            self.metadata = []
            self.needs_rebuild = False
