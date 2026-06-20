from app.rag.qdrant_client import QdrantManager
from app.models.document import DocumentChunk

def test_qdrant_manager_initialization():
    # Only testing initialization to avoid requiring a running Qdrant instance for unit tests
    manager = QdrantManager(url=":memory:")
    assert manager is not None
