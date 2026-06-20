# Enterprise MDR Platform - Phase 1: Intelligence & Dual-Brain Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish the foundational document ingestion pipeline, section-aware parser, and connections to the dual-brain knowledge layer (Qdrant vector DB and Neo4j graph DB).

**Architecture:** A Python backend module that takes PDF documents, extracts text with section metadata, chunks the data, and interfaces with local Docker instances of Qdrant and Neo4j.

**Tech Stack:** Python 3.11+, pdfplumber, qdrant-client, neo4j, google-generativeai, pytest, Docker Compose.

## Global Constraints
- Python backend must be located in the `backend/` directory.
- All new Python files must have complete type hints.
- Tests must use `pytest` and reside in `backend/tests/`.

---

### Task 1: Environment Setup & Docker Infrastructure

**Files:**
- Create: `docker-compose.yml`
- Create: `backend/requirements.txt`
- Create: `backend/tests/__init__.py`

**Interfaces:**
- Produces: Running instances of Qdrant (port 6333) and Neo4j (port 7687)

- [ ] **Step 1: Create Docker Compose for databases**
```yaml
# docker-compose.yml
version: '3.8'
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
  neo4j:
    image: neo4j:latest
    environment:
      - NEO4J_AUTH=neo4j/testpassword
    ports:
      - "7474:7474"
      - "7687:7687"
```

- [ ] **Step 2: Create backend requirements**
```text
# backend/requirements.txt
fastapi>=0.100.0
uvicorn>=0.23.0
qdrant-client>=1.6.0
neo4j>=5.13.0
google-generativeai>=0.8.0
pdfplumber>=0.11.0
pytest>=8.0.0
pytest-asyncio>=0.21.0
pydantic>=2.4.0
pydantic-settings>=2.0.0
```

- [ ] **Step 3: Commit**
```bash
git add docker-compose.yml backend/requirements.txt backend/tests/__init__.py
git commit -m "chore: setup docker compose and backend requirements"
```

---

### Task 2: Core Configuration

**Files:**
- Create: `backend/app/core/config.py`
- Test: `backend/tests/test_config.py`

**Interfaces:**
- Produces: `Settings` class to manage DB URIs and API keys.

- [ ] **Step 1: Write the failing test**
```python
# backend/tests/test_config.py
import os
from app.core.config import get_settings

def test_settings_defaults():
    os.environ["GEMINI_API_KEY"] = "test_key"
    settings = get_settings()
    assert settings.QDRANT_URL == "http://localhost:6333"
    assert settings.NEO4J_URI == "bolt://localhost:7687"
    assert settings.NEO4J_USER == "neo4j"
    assert settings.GEMINI_API_KEY == "test_key"
```

- [ ] **Step 2: Run test to verify it fails**
Run: `python -m pytest backend/tests/test_config.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'app'"

- [ ] **Step 3: Write minimal implementation**
```python
# backend/app/core/config.py
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    QDRANT_URL: str = "http://localhost:6333"
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "testpassword"
    GEMINI_API_KEY: str

    class Config:
        env_file = ".env"

def get_settings() -> Settings:
    return Settings()
```
*Note: Create empty `backend/app/__init__.py` and `backend/app/core/__init__.py`.*

- [ ] **Step 4: Run test to verify it passes**
Run: `cd backend && set PYTHONPATH=. && python -m pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/core/config.py backend/tests/test_config.py backend/app/__init__.py backend/app/core/__init__.py
git commit -m "feat: add pydantic settings for core configuration"
```

---

### Task 3: Document Intelligence Parser

**Files:**
- Create: `backend/app/models/document.py`
- Create: `backend/app/intelligence/parser.py`
- Test: `backend/tests/test_parser.py`

**Interfaces:**
- Produces: `DocumentChunk` model containing `text`, `page_number`, `section_name`.
- Produces: `parse_document(filepath: str) -> list[DocumentChunk]`

- [ ] **Step 1: Write the failing test**
```python
# backend/tests/test_parser.py
from app.models.document import DocumentChunk
from app.intelligence.parser import parse_document
import os

def test_parse_mock_document(tmp_path):
    # We test the interface using a mock text file instead of PDF for unit testing speed
    test_file = tmp_path / "test_doc.txt"
    test_file.write_text("1. Device Description\nThis is a scalpel.\n2. State of the Art\nIt cuts things.")
    
    chunks = parse_document(str(test_file))
    
    assert len(chunks) > 0
    assert isinstance(chunks[0], DocumentChunk)
    assert chunks[0].section_name == "1. Device Description"
    assert "scalpel" in chunks[0].text
```

- [ ] **Step 2: Run test to verify it fails**
Run: `cd backend && set PYTHONPATH=. && python -m pytest tests/test_parser.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'app.models'"

- [ ] **Step 3: Write data model**
```python
# backend/app/models/document.py
from pydantic import BaseModel
from typing import Optional

class DocumentChunk(BaseModel):
    text: str
    page_number: int
    paragraph_index: int
    section_name: str
    document_id: str
```
*Note: Create `backend/app/models/__init__.py`.*

- [ ] **Step 4: Write minimal implementation**
```python
# backend/app/intelligence/parser.py
from app.models.document import DocumentChunk
import re

def parse_document(filepath: str) -> list[DocumentChunk]:
    chunks = []
    current_section = "General"
    
    # Naive text parser for the test (PDF parsing to be added in future integration)
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    paragraph_idx = 0
    for line in lines:
        line = line.strip()
        if not line: continue
        
        # Detect section headers (e.g., "1. Device Description")
        if re.match(r'^\d+\.\s+[A-Z]', line):
            current_section = line
            continue
            
        chunks.append(DocumentChunk(
            text=line,
            page_number=1,
            paragraph_index=paragraph_idx,
            section_name=current_section,
            document_id="doc_1"
        ))
        paragraph_idx += 1
        
    return chunks
```
*Note: Create `backend/app/intelligence/__init__.py`.*

- [ ] **Step 5: Run test to verify it passes**
Run: `cd backend && set PYTHONPATH=. && python -m pytest tests/test_parser.py -v`
Expected: PASS

- [ ] **Step 6: Commit**
```bash
git add backend/app/models/document.py backend/app/intelligence/parser.py backend/tests/test_parser.py backend/app/models/__init__.py backend/app/intelligence/__init__.py
git commit -m "feat: add section-aware document parser and chunk model"
```

---

### Task 4: Qdrant Vector Client Interface

**Files:**
- Create: `backend/app/rag/qdrant_client.py`
- Test: `backend/tests/test_qdrant.py`

**Interfaces:**
- Consumes: `DocumentChunk`
- Produces: `QdrantManager.upsert_chunks(chunks: list[DocumentChunk])`

- [ ] **Step 1: Write the failing test**
```python
# backend/tests/test_qdrant.py
from app.rag.qdrant_client import QdrantManager
from app.models.document import DocumentChunk

def test_qdrant_manager_initialization():
    # Only testing initialization to avoid requiring a running Qdrant instance for unit tests
    manager = QdrantManager(url=":memory:")
    assert manager is not None
```

- [ ] **Step 2: Run test to verify it fails**
Run: `cd backend && set PYTHONPATH=. && python -m pytest tests/test_qdrant.py -v`
Expected: FAIL 

- [ ] **Step 3: Write minimal implementation**
```python
# backend/app/rag/qdrant_client.py
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from app.models.document import DocumentChunk

class QdrantManager:
    def __init__(self, url: str = "http://localhost:6333", collection_name: str = "mdr_docs"):
        self.client = QdrantClient(url=url) if url != ":memory:" else QdrantClient(location=":memory:")
        self.collection_name = collection_name
        
        # Ensure collection exists
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE),
            )

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]):
        # Implementation stub for future integration
        pass
```
*Note: Create `backend/app/rag/__init__.py`.*

- [ ] **Step 4: Run test to verify it passes**
Run: `cd backend && set PYTHONPATH=. && python -m pytest tests/test_qdrant.py -v`
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/rag/qdrant_client.py backend/tests/test_qdrant.py backend/app/rag/__init__.py
git commit -m "feat: add Qdrant vector db manager"
```

---

### Task 5: Neo4j Knowledge Graph Client Interface

**Files:**
- Create: `backend/app/graph/neo4j_client.py`
- Test: `backend/tests/test_neo4j.py`

**Interfaces:**
- Produces: `Neo4jManager.create_device_node(device_id: str, device_class: str)`

- [ ] **Step 1: Write the failing test**
```python
# backend/tests/test_neo4j.py
from app.graph.neo4j_client import Neo4jManager
from unittest.mock import MagicMock

def test_neo4j_manager_query():
    # Mock driver to test logic without DB
    manager = Neo4jManager("bolt://test", "neo4j", "test")
    manager.driver = MagicMock()
    
    manager.create_device_node("DEV_01", "Class III")
    manager.driver.execute_query.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**
Run: `cd backend && set PYTHONPATH=. && python -m pytest tests/test_neo4j.py -v`
Expected: FAIL 

- [ ] **Step 3: Write minimal implementation**
```python
# backend/app/graph/neo4j_client.py
from neo4j import GraphDatabase

class Neo4jManager:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def create_device_node(self, device_id: str, device_class: str):
        query = (
            "MERGE (d:Device {id: $device_id}) "
            "SET d.class = $device_class "
            "RETURN d"
        )
        self.driver.execute_query(query, device_id=device_id, device_class=device_class)
```
*Note: Create `backend/app/graph/__init__.py`.*

- [ ] **Step 4: Run test to verify it passes**
Run: `cd backend && set PYTHONPATH=. && python -m pytest tests/test_neo4j.py -v`
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/graph/neo4j_client.py backend/tests/test_neo4j.py backend/app/graph/__init__.py
git commit -m "feat: add Neo4j knowledge graph manager"
```
