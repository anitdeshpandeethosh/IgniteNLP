from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    QDRANT_URL: str = "http://localhost:6333"
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "testpassword"
    GEMINI_API_KEY: str = "your-api-key-here"

    class Config:
        env_file = ".env"

def get_settings() -> Settings:
    return Settings()
