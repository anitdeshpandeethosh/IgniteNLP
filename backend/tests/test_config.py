import os
from app.core.config import get_settings

def test_settings_defaults():
    os.environ["GEMINI_API_KEY"] = "test_key"
    settings = get_settings()
    assert settings.QDRANT_URL == "http://localhost:6333"
    assert settings.NEO4J_URI == "bolt://localhost:7687"
    assert settings.NEO4J_USER == "neo4j"
    assert settings.GEMINI_API_KEY == "test_key"
