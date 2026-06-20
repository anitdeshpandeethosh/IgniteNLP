from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from app.models.document import DocumentChunk
import google.generativeai as genai
import uuid

class QdrantManager:
    def __init__(self, collection_name: str = "guidelines"):
        # Local embedded vector DB
        self.client = QdrantClient(path="qdrant_db")
        self.collection_name = collection_name
        
        # Ensure collection exists
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
            )

    def _get_embedding(self, text: str) -> list[float]:
        result = genai.embed_content(
            model="models/gemini-embedding-2",
            content=text,
            task_type="retrieval_document"
        )
        return result['embedding']

    def ingest_guidelines(self, chunks: list[DocumentChunk]):
        if not chunks: return
        
        # Limit to first 15 chunks for the prototype to avoid free tier rate limits (100/min)
        chunks = chunks[:15]
        texts = [chunk.text for chunk in chunks]
        
        # Batch embed all texts in a single API call to avoid 100 req/min limit
        result = genai.embed_content(
            model="models/gemini-embedding-2",
            content=texts,
            task_type="retrieval_document"
        )
        embeddings = result['embedding']
        
        points = []
        for chunk, emb in zip(chunks, embeddings):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=emb,
                    payload={"text": chunk.text, "section": chunk.section_name}
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

    def search_guidelines(self, query: str, limit: int = 3) -> str:
        query_vector = self._get_embedding(query)
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit
        )
        context = "\n".join([f"- {res.payload['text']}" for res in results.points])
        return context
