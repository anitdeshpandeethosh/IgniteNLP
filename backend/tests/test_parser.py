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
