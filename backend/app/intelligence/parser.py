from app.models.document import DocumentChunk
import re
import pdfplumber

def parse_document(filepath: str) -> list[DocumentChunk]:
    chunks = []
    current_section = "General"
    
    if filepath.lower().endswith('.pdf'):
        try:
            with pdfplumber.open(filepath) as pdf:
                paragraph_idx = 0
                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if not text:
                        continue
                        
                    lines = text.split('\n')
                    for line in lines:
                        line = line.strip()
                        if not line: continue
                        
                        if re.match(r'^\d+\.\s+[A-Z]', line):
                            current_section = line
                            continue
                            
                        chunks.append(DocumentChunk(
                            text=line,
                            page_number=page_num,
                            paragraph_index=paragraph_idx,
                            section_name=current_section,
                            document_id="doc_1"
                        ))
                        paragraph_idx += 1
        except Exception as e:
            print(f"Error parsing PDF: {e}")
            # Fallback or just empty
    else:
        # Fallback to plain text reading
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
            
        paragraph_idx = 0
        for line in lines:
            line = line.strip()
            if not line: continue
            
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
