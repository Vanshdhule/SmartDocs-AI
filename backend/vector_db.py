# backend/vector_db.py
"""Workspace-aware ChromaDB wrapper with explicit distance semantics."""

import logging
import re
import uuid
from typing import Any, Dict, List, Optional

import chromadb

try:
    from config import (
        CHROMA_PERSIST_DIR, WORKSPACE_COLLECTION_PREFIX,
        DEFAULT_WORKSPACE_NAME, EMBEDDING_DIMENSION, EMBEDDING_MODEL,
    )
except ImportError:
    CHROMA_PERSIST_DIR = "data/chroma_db"
    WORKSPACE_COLLECTION_PREFIX = "smartdocs_"
    DEFAULT_WORKSPACE_NAME = "Default"
    EMBEDDING_DIMENSION = 2048
    EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"

logger = logging.getLogger("smartdocs.vector_db")


class VectorDBError(Exception):
    """Raised when vector-store operations fail."""


def _collection_name(collection: Any) -> str:
    """Handle Chroma releases returning either Collection objects or names."""
    return collection.name if hasattr(collection, "name") else str(collection)


def workspace_to_collection_name(workspace_name: str) -> str:
    """Map a workspace label to a Chroma-compatible collection name."""
    if not isinstance(workspace_name, str) or not workspace_name.strip():
        raise ValueError("Workspace name cannot be empty.")
    slug = re.sub(r"[^a-z0-9]+", "_", workspace_name.lower().strip()).strip("_")
    slug = (slug or "workspace")[:50]
    return f"{WORKSPACE_COLLECTION_PREFIX}{slug}"


class VectorDatabase:
    def __init__(
        self,
        persist_dir: str = CHROMA_PERSIST_DIR,
        workspace: str = DEFAULT_WORKSPACE_NAME,
    ):
        try:
            import os
            os.makedirs(persist_dir, exist_ok=True)
            self.persist_directory = persist_dir
            self.client = chromadb.PersistentClient(path=persist_dir)
            self.distance_space = "cosine"
            self.set_workspace(workspace)
        except Exception as exc:
            if isinstance(exc, VectorDBError):
                raise
            raise VectorDBError(f"Failed to initialise vector database: {exc}") from exc

    # ── Workspace management ──────────────────────────────────────────────────

    def set_workspace(self, workspace_name: str) -> None:
        if not isinstance(workspace_name, str) or not workspace_name.strip():
            raise VectorDBError("Workspace name cannot be empty.")
        self.workspace_name = workspace_name.strip()
        self.collection_name = workspace_to_collection_name(self.workspace_name)
        self.collection = self._get_or_create_collection()
        metadata = self.collection.metadata or {}
        self.distance_space = str(metadata.get("hnsw:space", "l2")).lower()
        if self.distance_space not in {"cosine", "l2", "ip"}:
            raise VectorDBError(
                f"Unsupported Chroma distance metric: {self.distance_space!r}."
            )
        logger.info(
            "VectorDB workspace '%s' → collection '%s' (metric=%s)",
            self.workspace_name, self.collection_name, self.distance_space,
        )

    def list_workspaces(self) -> List[Dict[str, Any]]:
        workspaces = []
        for item in self.client.list_collections():
            name = _collection_name(item)
            if not name.startswith(WORKSPACE_COLLECTION_PREFIX):
                continue
            try:
                collection = self.client.get_collection(name)
                metadata = collection.metadata or {}
                human_name = metadata.get("workspace") or (
                    name[len(WORKSPACE_COLLECTION_PREFIX):].replace("_", " ").title()
                )
                count = collection.count()
            except Exception:
                human_name, count = name, 0
            workspaces.append({
                "name": human_name,
                "collection_name": name,
                "chunk_count": count,
            })
        return workspaces

    def delete_workspace(self, workspace_name: str) -> None:
        collection_name = workspace_to_collection_name(workspace_name)
        try:
            self.client.delete_collection(collection_name)
            logger.info("Workspace deleted: '%s'", workspace_name)
        except Exception as exc:
            raise VectorDBError(
                f"Failed to delete workspace '{workspace_name}': {exc}"
            ) from exc

    def get_workspace_docs(self, workspace_name: str = None) -> List[str]:
        try:
            if workspace_name:
                collection = self.client.get_collection(
                    workspace_to_collection_name(workspace_name)
                )
            else:
                collection = self.collection
            result = collection.get(include=["metadatas"])
            seen, docs = set(), []
            for metadata in result.get("metadatas", []) or []:
                source = metadata.get("source_file")
                if source and source not in seen:
                    seen.add(source)
                    docs.append(source)
            return docs
        except Exception:
            return []

    def get_workspace_doc_stats(self) -> List[Dict[str, Any]]:
        try:
            result = self.collection.get(include=["metadatas"])
            counts: Dict[str, Dict[str, int]] = {}
            for metadata in result.get("metadatas", []) or []:
                source = metadata.get("source_file", "unknown")
                page = int(metadata.get("page_number") or 0)
                stats = counts.setdefault(source, {"chunks": 0, "max_page": 0})
                stats["chunks"] += 1
                stats["max_page"] = max(stats["max_page"], page)
            return [
                {"name": source, "chunks": stats["chunks"], "pages": stats["max_page"]}
                for source, stats in sorted(counts.items())
            ]
        except Exception:
            return []

    # ── Collection helpers ────────────────────────────────────────────────────

    def _get_or_create_collection(self):
        """Get an existing workspace collection or create a compatible one."""

        def create_collection():
            return self.client.create_collection(
                name=self.collection_name,
                metadata={
                    "workspace": self.workspace_name,
                    "description": f"SmartDocs AI — {self.workspace_name}",
                    "hnsw:space": "cosine",
                    "embedding_model": EMBEDDING_MODEL,
                    "embedding_dimension": EMBEDDING_DIMENSION,
                    "embedding_migration_status": "complete",
                },
            )

        existing_names = {
            _collection_name(item)
            for item in self.client.list_collections()
        }

        # No existing collection: create it with all metadata upfront.
        if self.collection_name not in existing_names:
            return create_collection()

        collection = self.client.get_collection(self.collection_name)
        metadata = dict(collection.metadata or {})
        chunk_count = collection.count()

        # 1. Workspace collision protection.
        stored_workspace = metadata.get("workspace")

        if stored_workspace:
            # Collection names are generated from a lowercase slug, so names
            # that differ only by letter case ("Harry" vs "harry") resolve to
            # the same collection. Treat those as the same logical workspace
            # and adopt the exact stored spelling. This is important because
            # _workspace_where() filters on workspace metadata; keeping the
            # requested lowercase spelling would hide the existing vectors.
            stored_workspace_name = str(stored_workspace).strip()
            if stored_workspace_name.casefold() != self.workspace_name.casefold():
                raise VectorDBError(
                    f"Workspace-name collision: '{self.workspace_name}' and "
                    f"'{stored_workspace_name}' map to the same Chroma collection."
                )

            if stored_workspace_name != self.workspace_name:
                logger.info(
                    "Workspace name '%s' matches existing workspace '%s' "
                    "case-insensitively; using the stored workspace name.",
                    self.workspace_name,
                    stored_workspace_name,
                )
                self.workspace_name = stored_workspace_name

        # 2. Never open an incomplete migration.
        migration_status = metadata.get("embedding_migration_status")

        if migration_status == "in_progress":
            raise VectorDBError(
                f"Workspace '{self.workspace_name}' has an incomplete "
                "embedding migration. Restore its backup before proceeding."
            )

        # 3. Existing non-empty collections must use the configured model.
        stored_model = metadata.get("embedding_model")
        stored_dimension = metadata.get("embedding_dimension")

        if chunk_count > 0:

            if not stored_model:
                raise VectorDBError(
                    f"Workspace '{self.workspace_name}' contains {chunk_count} "
                    "chunks without embedding-model metadata. Re-index or "
                    "migrate the collection before querying."
                )

            if stored_model != EMBEDDING_MODEL:
                raise VectorDBError(
                    f"Workspace uses '{stored_model}', but the configured "
                    f"model is '{EMBEDDING_MODEL}'. Re-index the workspace."
                )

            if int(stored_dimension or 0) != EMBEDDING_DIMENSION:
                raise VectorDBError(
                    f"Embedding dimension mismatch: stored={stored_dimension}, "
                    f"configured={EMBEDDING_DIMENSION}."
                )

            # ChromaDB does not allow changing the distance metric after creation.
            # Treat None as "cosine" (default for migrated collections).
            stored_space = metadata.get("hnsw:space") or "cosine"

            if stored_space != "cosine":
                raise VectorDBError(
                    f"Workspace uses distance metric '{stored_space}', "
                    "but SmartDocs AI requires 'cosine'. A non-empty "
                    "collection must be re-indexed into a new collection."
                )

            return collection

        # 4. Empty collections contain no old vectors.
        # If their configuration is outdated, recreate them instead of
        # calling collection.modify(metadata=...), which cannot change
        # the immutable HNSW distance configuration.
        needs_recreation = (
            stored_model != EMBEDDING_MODEL
            or int(stored_dimension or 0) != EMBEDDING_DIMENSION
            or (metadata.get("hnsw:space") or "cosine") != "cosine"
            or migration_status != "complete"
        )

        if needs_recreation:
            logger.info(
                "Recreating empty collection '%s' with current embedding "
                "configuration.",
                self.collection_name,
            )

            self.client.delete_collection(self.collection_name)

            return create_collection()

        return collection

    def check_collection_exists(self) -> bool:
        names = {_collection_name(item) for item in self.client.list_collections()}
        return self.collection_name in names

    def verify_connection(self) -> bool:
        try:
            self.client.list_collections()
            return True
        except Exception:
            return False

    # ── CRUD ──────────────────────────────────────────────────────────────────

    def add_documents(self, chunks: List[Dict[str, Any]]) -> None:
        if not chunks:
            return
        try:
            ids, embeddings, documents, metadatas = [], [], [], []
            for chunk in chunks:
                chunk_id = chunk.get("chunk_id") or str(uuid.uuid4())
                if not chunk_id:
                    raise ValueError("Chunk ID cannot be empty.")
                ids.append(str(chunk_id))
                embeddings.append(chunk["embedding"])
                documents.append(chunk["text"])
                metadata = {
                    "source_file": chunk["source_file"],
                    "page_number": int(chunk["page_number"]),
                    "chunk_index": int(chunk["chunk_index"]),
                    "token_count": int(chunk["token_count"]),
                    "workspace": self.workspace_name,
                }
                if chunk.get("document_id"):
                    metadata["document_id"] = str(chunk["document_id"])
                metadatas.append(metadata)

            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate chunk IDs found within one add_documents batch.")
            if any(len(vector) != EMBEDDING_DIMENSION for vector in embeddings):
                raise ValueError(
                    f"Every embedding must have {EMBEDDING_DIMENSION} dimensions."
                )

            # Upsert supports safe content-version replacement; the ingestion
            # pipeline keeps old-version IDs until all new batches are stored.
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorDBError(f"Failed to upsert documents: {exc}") from exc

    def _workspace_where(self, where: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if where is not None and not isinstance(where, dict):
            raise VectorDBError("Search filters must be a metadata-filter dictionary.")
        conditions = [{"workspace": self.workspace_name}]
        if where:
            requested_workspace = where.get("workspace")
            if requested_workspace is not None and requested_workspace != self.workspace_name:
                raise VectorDBError("A query cannot cross the active workspace boundary.")
            for key, value in where.items():
                if key == "workspace":
                    continue
                if key.startswith("$") and key not in {"$and", "$or"}:
                    raise VectorDBError(f"Unsupported metadata filter operator: {key}")
                conditions.append({key: value})
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def query_documents(
        self,
        query_embedding: List[float],
        n_results: int = 10,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            count = self.collection.count()
            if count == 0:
                return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
            safe_n = max(1, min(int(n_results), count))
            return self.collection.query(
                query_embeddings=[query_embedding],
                n_results=safe_n,
                where=self._workspace_where(where),
                include=["documents", "metadatas", "distances"],
            )
        except VectorDBError:
            raise
        except Exception as exc:
            raise VectorDBError(f"Failed to query documents: {exc}") from exc

    def delete_documents(self, doc_ids: List[str]) -> None:
        if not doc_ids:
            return
        try:
            # Smaller delete batches avoid very large request payloads.
            for start in range(0, len(doc_ids), 1000):
                self.collection.delete(ids=doc_ids[start:start + 1000])
        except Exception as exc:
            raise VectorDBError(f"Failed to delete documents: {exc}") from exc

    def get_source_file_ids(self, source_file: str) -> List[str]:
        try:
            result = self.collection.get(
                where={"source_file": source_file}, include=[],
            )
            return result.get("ids", []) or []
        except Exception as exc:
            raise VectorDBError(
                f"Failed to look up chunks for '{source_file}': {exc}"
            ) from exc

    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            count = self.collection.count()
            metadata = self.collection.metadata or {}
            return {
                "collection_name": self.collection_name,
                "workspace": self.workspace_name,
                "count": count,
                "persist_directory": self.persist_directory,
                "is_empty": count == 0,
                "distance_space": self.distance_space,
                "embedding_model": metadata.get("embedding_model") or "legacy/unknown",
                "embedding_dimension": metadata.get("embedding_dimension") or "legacy/unknown",
            }
        except Exception as exc:
            raise VectorDBError(f"Failed to fetch stats: {exc}") from exc

    def get_all_documents(self, limit: int = 10) -> Dict[str, Any]:
        try:
            return self.collection.get(limit=max(1, int(limit)))
        except Exception as exc:
            raise VectorDBError(f"Failed to retrieve documents: {exc}") from exc

    def update_document(
        self,
        doc_id: str,
        embedding: Optional[List[float]] = None,
        document: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> None:
        try:
            self.collection.update(
                ids=[doc_id],
                embeddings=[embedding] if embedding is not None else None,
                documents=[document] if document is not None else None,
                metadatas=[metadata] if metadata is not None else None,
            )
        except Exception as exc:
            raise VectorDBError(f"Failed to update document: {exc}") from exc
