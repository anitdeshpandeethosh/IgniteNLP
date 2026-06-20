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
