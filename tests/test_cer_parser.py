import os
import tempfile
from src.cer_parser import parse_cer


def test_parse_plain_text_file():
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write("Section 1: Device Description\nThe CardioStent X200 is a Class III implantable device.")
        f.flush()
        path = f.name

    try:
        text = parse_cer(path)
        assert "CardioStent X200" in text
        assert "Class III" in text
    finally:
        os.unlink(path)


def test_parse_markdown_file():
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", delete=False, encoding="utf-8"
    ) as f:
        f.write("# Clinical Evaluation Report\n\n## 1. Device Description\n\nThe device is implantable.")
        f.flush()
        path = f.name

    try:
        text = parse_cer(path)
        assert "Clinical Evaluation Report" in text
        assert "implantable" in text
    finally:
        os.unlink(path)


def test_parse_nonexistent_file_raises():
    try:
        parse_cer("nonexistent_file_xyz.pdf")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass
