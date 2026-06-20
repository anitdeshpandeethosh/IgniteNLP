from pydantic import BaseModel
from typing import Optional

class DocumentChunk(BaseModel):
    text: str
    page_number: int
    paragraph_index: int
    section_name: str
    document_id: str
