from types import SimpleNamespace

import pytest

from backend.vector_db import VectorDatabase, VectorDBError


class FakeCollection:
    def __init__(self, metadata, count=1):
        self.metadata = metadata
        self._count = count

    def count(self):
        return self._count


class FakeClient:
    def __init__(self, collection):
        self.collection = collection

    def list_collections(self):
        return [SimpleNamespace(name="smartdocs_harry")]

    def get_collection(self, name):
        assert name == "smartdocs_harry"
        return self.collection


def build_db(stored_workspace, requested_workspace="harry"):
    db = VectorDatabase.__new__(VectorDatabase)
    db.client = FakeClient(
        FakeCollection(
            {
                "workspace": stored_workspace,
                "embedding_model": "nvidia/nemotron-3.5-embed-1b",
                "embedding_dimension": 2048,
                "hnsw:space": "cosine",
                "embedding_migration_status": "complete",
            }
        )
    )
    db.collection_name = "smartdocs_harry"
    db.workspace_name = requested_workspace
    return db


def test_case_only_difference_reuses_existing_workspace_and_canonical_name():
    db = build_db("Harry")

    collection = db._get_or_create_collection()

    assert collection is db.client.collection
    assert db.workspace_name == "Harry"
    # The existing chunk metadata uses "Harry". The active filter must too,
    # otherwise queries would silently return no existing vectors.
    assert db._workspace_where(None) == {"workspace": "Harry"}


def test_exact_name_remains_unchanged():
    db = build_db("harry")

    db._get_or_create_collection()

    assert db.workspace_name == "harry"


def test_real_slug_collision_with_different_name_still_raises():
    # "Harry!" and "Harry" map to the same slug, but are not merely a
    # capitalization difference. Preserve the collision protection.
    db = build_db("Harry!", requested_workspace="Harry")

    with pytest.raises(VectorDBError, match="Workspace-name collision"):
        db._get_or_create_collection()
