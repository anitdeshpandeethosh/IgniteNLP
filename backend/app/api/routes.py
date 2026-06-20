from fastapi import APIRouter, UploadFile, File
from app.intelligence.parser import parse_document
from app.agents.chief import ChiefAuditor
from app.rag.qdrant_client import QdrantManager
import shutil
import os

router = APIRouter()
auditor = ChiefAuditor()
qdrant = QdrantManager()

@router.post("/api/guidelines")
async def upload_guidelines(file: UploadFile = File(...)):
    file_location = f"temp_{file.filename}"
    with open(file_location, "wb+") as file_object:
        shutil.copyfileobj(file.file, file_object)
    try:
        chunks = parse_document(file_location)
        qdrant.ingest_guidelines(chunks)
        return {"status": "success", "message": f"Ingested {len(chunks)} guideline chunks into vector database."}
    finally:
        if os.path.exists(file_location):
            os.remove(file_location)

@router.post("/api/audit")
async def audit_document(file: UploadFile = File(...)):
    file_location = f"temp_{file.filename}"
    with open(file_location, "wb+") as file_object:
        shutil.copyfileobj(file.file, file_object)
        
    try:
        # Step 1: Intelligence Parsing
        chunks = parse_document(file_location)
        
        # Step 2: Agent Orchestration with RAG
        results = await auditor.run_audit(chunks, qdrant)
        
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_extracted": len(chunks),
            "results": results
        }
    finally:
        if os.path.exists(file_location):
            os.remove(file_location)
