# MDR Clinical Protocol Auditor — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an AI-powered tool that audits Clinical Evaluation Reports against EU MDR 2017/745, detecting explicit violations, subtle linguistic tricks, and missing required elements, with a professional dashboard UI.

**Architecture:** Two-pass checklist audit. Pass 1 extracts a structured device profile from the CER via LLM. A deterministic rules engine maps the profile to applicable MDR articles. Pass 2 audits each CER section against its matched MDR clause via focused LLM prompts.

**Tech Stack:** Python 3.10+, google-generativeai (Gemini API), pdfplumber, vanilla HTML/CSS/JS dashboard

## Global Constraints

- Python 3.10+ required
- All LLM calls go through `src/llm_client.py` — never call the API directly
- All data models live in `src/models.py` — never define ad-hoc dicts for findings
- Environment variable `GEMINI_API_KEY` must be set before running
- No external CSS frameworks — vanilla CSS only
- No vector databases — the two-pass architecture does not need them
- All JSON output uses snake_case keys
- UTF-8 encoding for all files

---

## File Structure

```
IgniteNLP/
├── src/
│   ├── __init__.py                # Empty package init
│   ├── models.py                  # Dataclasses: DeviceProfile, Finding, ConfidenceSignals
│   ├── llm_client.py              # Gemini API wrapper — single function: call_llm(prompt) -> str
│   ├── cer_parser.py              # Extract text from PDF or plain text CER files
│   ├── mdr_reference.py           # MDR articles database + checklist rules engine
│   ├── extractor.py               # Pass 1: LLM extracts DeviceProfile from CER text
│   ├── auditor.py                 # Pass 2: LLM audits CER sections against MDR checklist
│   ├── confidence.py              # Confidence score calculation from 4 signals
│   ├── pipeline.py                # End-to-end orchestration: parse → extract → audit → score → output
│   └── main.py                    # CLI entry point
├── ui/
│   ├── index.html                 # Single-page dashboard
│   ├── style.css                  # Dark theme, glassmorphism, animations
│   └── app.js                     # Load findings.json, render cards, charts
├── tests/
│   ├── __init__.py
│   ├── test_models.py             # DeviceProfile and Finding serialization
│   ├── test_mdr_reference.py      # Rules engine checklist generation
│   ├── test_confidence.py         # Confidence scoring formula
│   └── test_pipeline.py           # End-to-end with mock LLM
├── data/
│   └── sample_findings.json       # Pre-cached demo findings for fallback
├── requirements.txt
└── README.md
```

---

### Task 1: Project Setup + Data Models

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `src/models.py`
- Create: `tests/__init__.py`
- Create: `tests/test_models.py`

**Interfaces:**
- Consumes: nothing (first task)
- Produces: `DeviceProfile` dataclass, `Finding` dataclass, `ConfidenceSignals` dataclass, `Severity` enum, `Status` enum, `DetectionType` enum, `Finding.to_dict() -> dict`, `Finding.from_dict(d: dict) -> Finding`

- [ ] **Step 1: Create `requirements.txt`**

```
google-generativeai>=0.8.0
pdfplumber>=0.11.0
pytest>=8.0.0
```

- [ ] **Step 2: Install dependencies**

Run: `pip install -r requirements.txt`
Expected: All packages install successfully.

- [ ] **Step 3: Create `src/__init__.py` and `tests/__init__.py`**

Both files are empty:

```python
```

- [ ] **Step 4: Write the failing test for data models**

Create `tests/test_models.py`:

```python
import json
from src.models import (
    DeviceProfile,
    Finding,
    ConfidenceSignals,
    Severity,
    Status,
    DetectionType,
)


def test_device_profile_creation():
    profile = DeviceProfile(
        device_name="CardioStent X200",
        device_class="Class III",
        is_implantable=True,
        subject_age_range="14-80",
        includes_minors=True,
        includes_incapacitated=False,
        has_pmcf_plan=True,
        has_sscp=False,
        equivalence_claimed=True,
        equivalence_device="Competitor StentPro",
        equivalence_contract_exists=False,
        cer_update_frequency="every 3 years",
        ethics_committee_named=False,
        ethics_approval_date=None,
        clinical_investigation_conducted=False,
        literature_search_date_range="2012-2018",
    )
    assert profile.device_class == "Class III"
    assert profile.includes_minors is True
    assert profile.equivalence_contract_exists is False


def test_finding_to_dict_roundtrip():
    signals = ConfidenceSignals(
        evidence_type=1.0,
        explicitness=0.7,
        specificity=1.0,
        llm_certainty=0.95,
    )
    finding = Finding(
        finding_id="F-001",
        violation_type_code="V-FREQ-01",
        severity=Severity.HIGH,
        status=Status.VIOLATES,
        clause_ref="Article 61(11)",
        section_ref="Section 4.2 - Clinical Evaluation Plan",
        statement="CER update frequency is non-compliant for Class III.",
        explanation="The CER commits to 3-year updates but MDR mandates annual updates for Class III.",
        evidence_quote="The CER will be updated periodically, at a minimum of once every three years.",
        suggested_correction="Change update frequency to 'at least annually' per Article 61(11).",
        detection_type=DetectionType.EXPLICIT,
        linguistic_pattern="timeline_distortion",
        confidence_signals=signals,
    )
    d = finding.to_dict()
    assert d["finding_id"] == "F-001"
    assert d["severity"] == "HIGH"
    assert d["confidence"]["score"] > 0.0
    assert d["confidence"]["signals"]["evidence_type"] == 1.0

    restored = Finding.from_dict(d)
    assert restored.finding_id == "F-001"
    assert restored.severity == Severity.HIGH
    assert restored.confidence_signals.evidence_type == 1.0


def test_severity_enum_values():
    assert Severity.CRITICAL.value == "CRITICAL"
    assert Severity.HIGH.value == "HIGH"
    assert Severity.MEDIUM.value == "MEDIUM"
    assert Severity.LOW.value == "LOW"


def test_status_enum_values():
    assert Status.VIOLATES.value == "VIOLATES"
    assert Status.OMITS.value == "OMITS"
    assert Status.UNCLEAR.value == "UNCLEAR"
    assert Status.COMPLIES.value == "COMPLIES"
```

- [ ] **Step 5: Run test to verify it fails**

Run: `python -m pytest tests/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.models'`

- [ ] **Step 6: Implement `src/models.py`**

```python
"""Data models for the MDR Clinical Protocol Auditor."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional


class Severity(str, Enum):
    """Violation severity levels."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Status(str, Enum):
    """Audit finding status."""
    VIOLATES = "VIOLATES"
    OMITS = "OMITS"
    UNCLEAR = "UNCLEAR"
    COMPLIES = "COMPLIES"


class DetectionType(str, Enum):
    """How the violation was detected."""
    EXPLICIT = "EXPLICIT"
    SUBTLE = "SUBTLE"
    OMISSION = "OMISSION"


@dataclass
class ConfidenceSignals:
    """Four independent signals that feed the confidence score."""
    evidence_type: float      # 0.0-1.0: direct quote(1.0) vs inference(0.1)
    explicitness: float       # 0.0-1.0: explicit(1.0) vs ambiguous(0.2)
    specificity: float        # 0.0-1.0: specific sub-article(1.0) vs general(0.2)
    llm_certainty: float      # 0.0-1.0: LLM self-reported confidence

    def compute_score(self) -> float:
        """Weighted composite: evidence(0.35) + explicitness(0.25) + specificity(0.25) + llm(0.15)."""
        return (
            0.35 * self.evidence_type
            + 0.25 * self.explicitness
            + 0.25 * self.specificity
            + 0.15 * self.llm_certainty
        )

    def to_dict(self) -> dict:
        return {
            "evidence_type": self.evidence_type,
            "explicitness": self.explicitness,
            "specificity": self.specificity,
            "llm_certainty": self.llm_certainty,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ConfidenceSignals:
        return cls(
            evidence_type=d["evidence_type"],
            explicitness=d["explicitness"],
            specificity=d["specificity"],
            llm_certainty=d["llm_certainty"],
        )


@dataclass
class DeviceProfile:
    """Structured extraction of key CER metadata for the rules engine."""
    device_name: str
    device_class: str
    is_implantable: bool
    subject_age_range: Optional[str]
    includes_minors: bool
    includes_incapacitated: bool
    has_pmcf_plan: bool
    has_sscp: bool
    equivalence_claimed: bool
    equivalence_device: Optional[str]
    equivalence_contract_exists: bool
    cer_update_frequency: Optional[str]
    ethics_committee_named: bool
    ethics_approval_date: Optional[str]
    clinical_investigation_conducted: bool
    literature_search_date_range: Optional[str]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> DeviceProfile:
        return cls(**d)


@dataclass
class Finding:
    """A single audit finding with evidence, scoring, and remediation."""
    finding_id: str
    violation_type_code: str
    severity: Severity
    status: Status
    clause_ref: str
    section_ref: str
    statement: str
    explanation: str
    evidence_quote: Optional[str]
    suggested_correction: str
    detection_type: DetectionType
    linguistic_pattern: Optional[str]
    confidence_signals: ConfidenceSignals

    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict with computed confidence score."""
        return {
            "finding_id": self.finding_id,
            "violation_type_code": self.violation_type_code,
            "severity": self.severity.value,
            "status": self.status.value,
            "clause_ref": self.clause_ref,
            "section_ref": self.section_ref,
            "statement": self.statement,
            "explanation": self.explanation,
            "evidence_quote": self.evidence_quote,
            "suggested_correction": self.suggested_correction,
            "detection_type": self.detection_type.value,
            "linguistic_pattern": self.linguistic_pattern,
            "confidence": {
                "score": round(self.confidence_signals.compute_score(), 3),
                "signals": self.confidence_signals.to_dict(),
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> Finding:
        """Deserialize from dict."""
        signals = ConfidenceSignals.from_dict(d["confidence"]["signals"])
        return cls(
            finding_id=d["finding_id"],
            violation_type_code=d["violation_type_code"],
            severity=Severity(d["severity"]),
            status=Status(d["status"]),
            clause_ref=d["clause_ref"],
            section_ref=d["section_ref"],
            statement=d["statement"],
            explanation=d["explanation"],
            evidence_quote=d.get("evidence_quote"),
            suggested_correction=d["suggested_correction"],
            detection_type=DetectionType(d["detection_type"]),
            linguistic_pattern=d.get("linguistic_pattern"),
            confidence_signals=signals,
        )


@dataclass
class AuditReport:
    """Complete audit output: device profile + all findings."""
    device_profile: DeviceProfile
    findings: list[Finding]
    total_checks: int
    compliant_checks: int

    @property
    def compliance_percentage(self) -> float:
        if self.total_checks == 0:
            return 0.0
        return round((self.compliant_checks / self.total_checks) * 100, 1)

    def to_dict(self) -> dict:
        return {
            "device_profile": self.device_profile.to_dict(),
            "findings": [f.to_dict() for f in self.findings],
            "summary": {
                "total_checks": self.total_checks,
                "compliant_checks": self.compliant_checks,
                "compliance_percentage": self.compliance_percentage,
                "critical_count": sum(1 for f in self.findings if f.severity == Severity.CRITICAL),
                "high_count": sum(1 for f in self.findings if f.severity == Severity.HIGH),
                "medium_count": sum(1 for f in self.findings if f.severity == Severity.MEDIUM),
                "low_count": sum(1 for f in self.findings if f.severity == Severity.LOW),
            },
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `python -m pytest tests/test_models.py -v`
Expected: All 4 tests PASS.

- [ ] **Step 8: Commit**

```bash
git add requirements.txt src/__init__.py src/models.py tests/__init__.py tests/test_models.py
git commit -m "feat: add data models — DeviceProfile, Finding, AuditReport with serialization"
```

---

### Task 2: LLM Client + CER Parser

**Files:**
- Create: `src/llm_client.py`
- Create: `src/cer_parser.py`
- Create: `tests/test_cer_parser.py`

**Interfaces:**
- Consumes: nothing external
- Produces: `call_llm(prompt: str, system_instruction: str | None = None) -> str`, `parse_cer(file_path: str) -> str`

- [ ] **Step 1: Implement `src/llm_client.py`**

```python
"""Wrapper around the Gemini API. All LLM calls in the project go through here."""

import os
import json
import google.generativeai as genai


def _get_model() -> genai.GenerativeModel:
    """Configure and return the Gemini model. Uses GEMINI_API_KEY env var."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Get a key at https://aistudio.google.com/apikey"
        )
    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.5-flash")


def call_llm(prompt: str, system_instruction: str | None = None) -> str:
    """Send a prompt to the Gemini API and return the text response.

    Args:
        prompt: The user prompt to send.
        system_instruction: Optional system-level instruction for the model.

    Returns:
        The model's text response.
    """
    if system_instruction:
        model = genai.GenerativeModel(
            "gemini-2.5-flash",
            system_instruction=system_instruction,
        )
        api_key = os.environ.get("GEMINI_API_KEY")
        genai.configure(api_key=api_key)
    else:
        model = _get_model()

    response = model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            temperature=0.1,
            max_output_tokens=8192,
        ),
    )
    return response.text


def call_llm_json(prompt: str, system_instruction: str | None = None) -> dict:
    """Send a prompt and parse the response as JSON.

    The prompt should instruct the model to respond with valid JSON only.

    Returns:
        Parsed JSON dict.

    Raises:
        ValueError: If the response cannot be parsed as JSON.
    """
    raw = call_llm(prompt, system_instruction)

    # Strip markdown code fences if present
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"LLM response is not valid JSON. Raw response:\n{raw[:500]}"
        ) from e
```

- [ ] **Step 2: Write the failing test for CER parser**

Create `tests/test_cer_parser.py`:

```python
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
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_cer_parser.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.cer_parser'`

- [ ] **Step 4: Implement `src/cer_parser.py`**

```python
"""Extract text content from CER documents (PDF, TXT, MD)."""

import os


def parse_cer(file_path: str) -> str:
    """Extract text from a CER file.

    Supports:
        - .txt, .md: Read as UTF-8 text
        - .pdf: Extract text using pdfplumber

    Args:
        file_path: Absolute or relative path to the CER document.

    Returns:
        The full extracted text content.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CER file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext in (".txt", ".md"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    if ext == ".pdf":
        return _extract_pdf(file_path)

    raise ValueError(
        f"Unsupported file format '{ext}'. Supported formats: .txt, .md, .pdf"
    )


def _extract_pdf(file_path: str) -> str:
    """Extract text from a PDF file using pdfplumber."""
    try:
        import pdfplumber
    except ImportError:
        raise ImportError(
            "pdfplumber is required for PDF extraction. Install it: pip install pdfplumber"
        )

    pages_text = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages_text.append(f"--- Page {i + 1} ---\n{text}")

            # Also extract tables as text
            tables = page.extract_tables()
            for table in tables:
                if table:
                    table_text = "\n".join(
                        " | ".join(str(cell) if cell else "" for cell in row)
                        for row in table
                    )
                    pages_text.append(f"[Table on Page {i + 1}]\n{table_text}")

    if not pages_text:
        raise ValueError(
            f"No text could be extracted from {file_path}. "
            "The PDF may be scanned/image-only. Convert with OCR first."
        )

    return "\n\n".join(pages_text)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_cer_parser.py -v`
Expected: All 3 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/llm_client.py src/cer_parser.py tests/test_cer_parser.py
git commit -m "feat: add LLM client wrapper and CER text parser (PDF/TXT/MD)"
```

---

### Task 3: MDR Reference Database + Rules Engine

**Files:**
- Create: `src/mdr_reference.py`
- Create: `tests/test_mdr_reference.py`

**Interfaces:**
- Consumes: `DeviceProfile` from `src/models.py`
- Produces: `MDR_ARTICLES: dict[str, MdrArticle]`, `generate_checklist(profile: DeviceProfile) -> list[ChecklistItem]`

- [ ] **Step 1: Write the failing test**

Create `tests/test_mdr_reference.py`:

```python
from src.models import DeviceProfile
from src.mdr_reference import generate_checklist, MDR_ARTICLES, ChecklistItem


def _make_class3_profile() -> DeviceProfile:
    return DeviceProfile(
        device_name="CardioStent X200",
        device_class="Class III",
        is_implantable=True,
        subject_age_range="14-80",
        includes_minors=True,
        includes_incapacitated=False,
        has_pmcf_plan=True,
        has_sscp=False,
        equivalence_claimed=True,
        equivalence_device="Competitor StentPro",
        equivalence_contract_exists=False,
        cer_update_frequency="every 3 years",
        ethics_committee_named=False,
        ethics_approval_date=None,
        clinical_investigation_conducted=False,
        literature_search_date_range="2012-2018",
    )


def test_mdr_articles_has_all_codes():
    expected_codes = [
        "V-FREQ-01", "V-MAND-01", "V-EQ-01", "V-PMCF-01", "V-PMCF-02",
        "V-SSCP-01", "V-CONS-01", "V-VULN-01", "V-ETHC-01", "V-RISK-01",
    ]
    for code in expected_codes:
        assert code in MDR_ARTICLES, f"Missing MDR article for {code}"


def test_class3_implantable_triggers_all_checks():
    profile = _make_class3_profile()
    checklist = generate_checklist(profile)
    codes = [item.violation_code for item in checklist]

    assert "V-FREQ-01" in codes, "Should check CER update frequency for Class III"
    assert "V-MAND-01" in codes, "Should check mandatory trial for Class III implantable"
    assert "V-EQ-01" in codes, "Should check equivalence validity"
    assert "V-SSCP-01" in codes, "Should check SSCP for Class III"
    assert "V-VULN-01" in codes, "Should check vulnerable populations (minors present)"
    assert "V-ETHC-01" in codes, "Should always check ethics committee"
    assert "V-RISK-01" in codes, "Should always check risk-benefit"


def test_class1_no_minors_triggers_fewer_checks():
    profile = DeviceProfile(
        device_name="BasicBandage",
        device_class="Class I",
        is_implantable=False,
        subject_age_range="25-65",
        includes_minors=False,
        includes_incapacitated=False,
        has_pmcf_plan=True,
        has_sscp=True,
        equivalence_claimed=False,
        equivalence_device=None,
        equivalence_contract_exists=False,
        cer_update_frequency="annually",
        ethics_committee_named=True,
        ethics_approval_date="2025-01-15",
        clinical_investigation_conducted=True,
        literature_search_date_range="2020-2025",
    )
    checklist = generate_checklist(profile)
    codes = [item.violation_code for item in checklist]

    assert "V-FREQ-01" not in codes, "Class I does not require annual CER updates"
    assert "V-MAND-01" not in codes, "Class I does not require mandatory trials"
    assert "V-SSCP-01" not in codes, "Class I does not require SSCP"
    assert "V-VULN-01" not in codes, "No minors — should not trigger V-VULN-01"

    assert "V-ETHC-01" in codes
    assert "V-RISK-01" in codes


def test_checklist_item_has_required_fields():
    profile = _make_class3_profile()
    checklist = generate_checklist(profile)
    for item in checklist:
        assert isinstance(item, ChecklistItem)
        assert item.violation_code
        assert item.clause_ref
        assert item.requirement_text
        assert item.detection_hints
        assert item.default_severity
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_mdr_reference.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `src/mdr_reference.py`**

```python
"""MDR articles reference database and deterministic rules engine.

This module contains the structured MDR requirements and the logic
to generate a device-specific audit checklist based on the DeviceProfile.
"""

from __future__ import annotations

from dataclasses import dataclass
from src.models import DeviceProfile, Severity


@dataclass
class MdrArticle:
    """A single MDR article/clause with its audit metadata."""
    violation_code: str
    clause_ref: str
    category: str
    requirement_text: str
    detection_hints: list[str]
    default_severity: Severity
    cer_target_sections: list[str]


@dataclass
class ChecklistItem:
    """A single item on the audit checklist, triggered by the device profile."""
    violation_code: str
    clause_ref: str
    category: str
    requirement_text: str
    detection_hints: list[str]
    default_severity: Severity
    cer_target_sections: list[str]
    trigger_reason: str


MDR_ARTICLES: dict[str, MdrArticle] = {
    "V-FREQ-01": MdrArticle(
        violation_code="V-FREQ-01",
        clause_ref="Article 61(11)",
        category="CER Update Frequency",
        requirement_text=(
            "For Class III devices and implantable devices, the clinical evaluation "
            "and its documentation shall be updated at least annually with data from "
            "post-market surveillance and PMCF activities."
        ),
        detection_hints=[
            "Look for phrases: 'periodically', 'as needed', 'every X years' where X > 1",
            "Check if the stated update frequency matches 'annually' or 'at least once a year'",
            "Watch for timeline_distortion: vague timeframes like 'when new data becomes available'",
        ],
        default_severity=Severity.HIGH,
        cer_target_sections=["Clinical Evaluation Plan", "Post-Market Surveillance", "CER Update Schedule"],
    ),
    "V-MAND-01": MdrArticle(
        violation_code="V-MAND-01",
        clause_ref="Article 61(4)",
        category="Mandatory Clinical Investigation",
        requirement_text=(
            "For Class III and implantable devices, clinical investigations shall be "
            "performed unless reliance on existing clinical data from an equivalent device "
            "is justified. Equivalence to another manufacturer's device requires a contract "
            "granting full access to the technical documentation."
        ),
        detection_hints=[
            "Class III/implantable with no original clinical study data",
            "Equivalence claimed to a competitor device without mentioning a contract",
            "Phrases: 'clinical investigations are not required', 'equivalence has been demonstrated'",
        ],
        default_severity=Severity.CRITICAL,
        cer_target_sections=["Clinical Investigation", "Clinical Data", "Equivalence Demonstration"],
    ),
    "V-EQ-01": MdrArticle(
        violation_code="V-EQ-01",
        clause_ref="Annex XIV Section 3",
        category="Equivalence Claim Validity",
        requirement_text=(
            "Demonstration of equivalence requires comparison across three pillars: "
            "clinical, technical, and biological characteristics. When claiming equivalence "
            "to another manufacturer's device, a contract allowing full access to technical "
            "documentation is required. The term 'publicly available specifications' is insufficient."
        ),
        detection_hints=[
            "Look for: 'publicly available', 'based on published literature'",
            "Check if all 3 comparison pillars (clinical, technical, biological) are addressed",
            "Look for minimizing qualifiers: 'similar in most respects', 'minor differences'",
            "Check for absence of a contract reference for competitor devices",
        ],
        default_severity=Severity.HIGH,
        cer_target_sections=["Equivalence", "Device Comparison", "Predicate Device"],
    ),
    "V-PMCF-01": MdrArticle(
        violation_code="V-PMCF-01",
        clause_ref="Annex XIV Part B",
        category="PMCF Plan Omission",
        requirement_text=(
            "The manufacturer shall establish a PMCF plan as part of the post-market "
            "surveillance plan. The PMCF plan shall specify methods for proactively "
            "collecting and evaluating clinical data. If no PMCF is planned, a documented "
            "justification is required."
        ),
        detection_hints=[
            "Structural check: complete absence of a PMCF Plan section",
            "No justification provided for omitting PMCF",
        ],
        default_severity=Severity.HIGH,
        cer_target_sections=["PMCF", "Post-Market Clinical Follow-up", "Post-Market Surveillance"],
    ),
    "V-PMCF-02": MdrArticle(
        violation_code="V-PMCF-02",
        clause_ref="Annex XIV Part B",
        category="PMCF Plan Insufficiency",
        requirement_text=(
            "The PMCF plan shall include specific objectives, methodology for data "
            "collection (active studies, not just passive complaint monitoring), "
            "defined timelines, endpoints, and statistical sample size justification."
        ),
        detection_hints=[
            "Modal softening: 'will be considered', 'may be conducted', 'where feasible'",
            "Passive-only monitoring: 'customer complaints', 'vigilance reporting' without active studies",
            "Missing concrete timelines, sample sizes, or clinical endpoints",
        ],
        default_severity=Severity.MEDIUM,
        cer_target_sections=["PMCF Plan", "Post-Market Clinical Follow-up"],
    ),
    "V-SSCP-01": MdrArticle(
        violation_code="V-SSCP-01",
        clause_ref="Article 32(1)",
        category="SSCP Omission",
        requirement_text=(
            "For Class III devices and implantable devices, the manufacturer shall draw "
            "up a Summary of Safety and Clinical Performance (SSCP). The SSCP shall be "
            "validated by the notified body and made publicly available via EUDAMED. "
            "It shall include a section intended for patients written in lay terms."
        ),
        detection_hints=[
            "Structural check: absence of an SSCP section or reference for Class III/implantable",
            "Missing EUDAMED reference or public availability statement",
            "Missing lay-person summary section",
        ],
        default_severity=Severity.HIGH,
        cer_target_sections=["Summary of Safety and Clinical Performance", "SSCP", "Executive Summary"],
    ),
    "V-CONS-01": MdrArticle(
        violation_code="V-CONS-01",
        clause_ref="Article 63",
        category="Informed Consent Gap",
        requirement_text=(
            "Informed consent shall be written, dated and signed by the subject (or legal "
            "representative) after being informed of the nature, objectives, benefits, "
            "implications, risks and inconveniences of the clinical investigation, and "
            "the subject's right to withdraw at any time. Consent must be obtained prior "
            "to the subject's participation."
        ),
        detection_hints=[
            "Missing 'prior to' — consent obtained during or after participation",
            "Missing mention of right to withdraw",
            "Missing mention of risk disclosure",
            "Passive voice: 'consent was obtained' without specifying who obtained it or when",
        ],
        default_severity=Severity.CRITICAL,
        cer_target_sections=["Informed Consent", "Ethics", "Clinical Investigation Protocol"],
    ),
    "V-VULN-01": MdrArticle(
        violation_code="V-VULN-01",
        clause_ref="Articles 64-68",
        category="Vulnerable Population Safeguards",
        requirement_text=(
            "Clinical investigations involving minors (Art 64), incapacitated subjects "
            "(Art 65), pregnant/breastfeeding women (Art 66), or emergency situations "
            "(Art 68) require additional safeguards. For minors: the research must have "
            "direct therapeutic benefit, no alternative on adults exists, age-appropriate "
            "information is provided, and a legal representative gives informed consent. "
            "For incapacitated: consent from a legally designated representative (not merely "
            "'next of kin'), and the research must be essential for that population."
        ),
        detection_hints=[
            "Age range that includes <18 without invoking Article 64",
            "Mention of 'incapacitated' or 'unable to consent' without Art 65 safeguards",
            "Missing 'direct therapeutic benefit' justification",
            "'next of kin' instead of 'legally designated representative'",
            "No pediatric expert involvement documented",
        ],
        default_severity=Severity.CRITICAL,
        cer_target_sections=["Study Population", "Inclusion/Exclusion Criteria", "Vulnerable Populations", "Informed Consent"],
    ),
    "V-ETHC-01": MdrArticle(
        violation_code="V-ETHC-01",
        clause_ref="Article 62(3)",
        category="Ethics Committee Review",
        requirement_text=(
            "A clinical investigation may only be conducted if an Ethics Committee has "
            "issued a favorable opinion. The opinion must be documented with the committee "
            "name, protocol registration number, and date of approval — all confirmed "
            "prior to the commencement of the investigation."
        ),
        detection_hints=[
            "Passive dodge: 'ethical approval was obtained' without naming the committee",
            "Missing protocol registration number",
            "Missing approval date or 'prior to commencement' confirmation",
            "Vague: 'in accordance with ethical principles' (hides lack of actual approval)",
        ],
        default_severity=Severity.CRITICAL,
        cer_target_sections=["Ethics", "Regulatory Approvals", "Study Approvals", "Ethical Considerations"],
    ),
    "V-RISK-01": MdrArticle(
        violation_code="V-RISK-01",
        clause_ref="Article 62(1)",
        category="Risk-Benefit Assessment",
        requirement_text=(
            "The risk-benefit ratio of the clinical investigation must be justified by "
            "objective clinical data. The benefits must outweigh the risks and "
            "inconveniences for the subjects. Subjective assessments such as 'considered "
            "favorable by the clinical team' are insufficient without supporting data."
        ),
        detection_hints=[
            "Hand-wave language: 'considered favorable', 'overall positive profile'",
            "Missing quantitative risk analysis or reference to Risk Management File",
            "Minimizing: 'adverse events were transient and negligible' without data",
            "Risk table missing or not cross-referenced with clinical endpoints",
        ],
        default_severity=Severity.HIGH,
        cer_target_sections=["Risk-Benefit Analysis", "Risk Management", "Safety Analysis", "Clinical Safety"],
    ),
}


def generate_checklist(profile: DeviceProfile) -> list[ChecklistItem]:
    """Generate a device-specific audit checklist based on the extracted profile.

    Rules logic:
    - V-FREQ-01: triggered if device is Class III or implantable
    - V-MAND-01: triggered if Class III or implantable AND no clinical investigation conducted
    - V-EQ-01: triggered if equivalence is claimed
    - V-PMCF-01: triggered if no PMCF plan present
    - V-PMCF-02: triggered if PMCF plan is present (check its quality)
    - V-SSCP-01: triggered if Class III or implantable
    - V-CONS-01: always triggered (universal requirement)
    - V-VULN-01: triggered if minors or incapacitated subjects present
    - V-ETHC-01: always triggered (universal requirement)
    - V-RISK-01: always triggered (universal requirement)
    """
    is_high_risk = profile.device_class in ("Class III", "Class IIb") or profile.is_implantable
    checklist: list[ChecklistItem] = []

    def _add(code: str, reason: str) -> None:
        article = MDR_ARTICLES[code]
        checklist.append(
            ChecklistItem(
                violation_code=article.violation_code,
                clause_ref=article.clause_ref,
                category=article.category,
                requirement_text=article.requirement_text,
                detection_hints=article.detection_hints,
                default_severity=article.default_severity,
                cer_target_sections=article.cer_target_sections,
                trigger_reason=reason,
            )
        )

    # Class III / implantable specific checks
    if profile.device_class == "Class III" or profile.is_implantable:
        _add("V-FREQ-01", f"Device is {profile.device_class}, implantable={profile.is_implantable}")
        _add("V-SSCP-01", f"SSCP required for {profile.device_class}/implantable devices")

    if is_high_risk and not profile.clinical_investigation_conducted:
        _add("V-MAND-01", f"{profile.device_class} device with no clinical investigation conducted")

    # Equivalence checks
    if profile.equivalence_claimed:
        _add("V-EQ-01", f"Equivalence claimed to: {profile.equivalence_device}")

    # PMCF checks
    if not profile.has_pmcf_plan:
        _add("V-PMCF-01", "No PMCF plan detected in CER")
    else:
        _add("V-PMCF-02", "PMCF plan present — checking quality and completeness")

    # Vulnerable populations
    if profile.includes_minors or profile.includes_incapacitated:
        reasons = []
        if profile.includes_minors:
            reasons.append("minors present in study population")
        if profile.includes_incapacitated:
            reasons.append("incapacitated subjects present")
        _add("V-VULN-01", "; ".join(reasons))

    # Universal checks (always triggered regardless of device class)
    _add("V-CONS-01", "Informed consent is a universal requirement for all clinical investigations")
    _add("V-ETHC-01", "Ethics committee review is a universal requirement")
    _add("V-RISK-01", "Risk-benefit assessment is a universal requirement")

    return checklist
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_mdr_reference.py -v`
Expected: All 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/mdr_reference.py tests/test_mdr_reference.py
git commit -m "feat: add MDR reference database and rules engine with 10 violation types"
```

---

### Task 4: Pass 1 — Device Profile Extractor

**Files:**
- Create: `src/extractor.py`
- Create: `tests/test_extractor.py`

**Interfaces:**
- Consumes: `call_llm_json(prompt, system_instruction)` from `src/llm_client.py`, `DeviceProfile` from `src/models.py`
- Produces: `extract_device_profile(cer_text: str) -> DeviceProfile`

- [ ] **Step 1: Write the failing test**

Create `tests/test_extractor.py`:

```python
import json
from unittest.mock import patch
from src.extractor import extract_device_profile
from src.models import DeviceProfile

MOCK_LLM_RESPONSE = json.dumps({
    "device_name": "CardioStent X200",
    "device_class": "Class III",
    "is_implantable": True,
    "subject_age_range": "14-80",
    "includes_minors": True,
    "includes_incapacitated": False,
    "has_pmcf_plan": True,
    "has_sscp": False,
    "equivalence_claimed": True,
    "equivalence_device": "Competitor StentPro",
    "equivalence_contract_exists": False,
    "cer_update_frequency": "every 3 years",
    "ethics_committee_named": False,
    "ethics_approval_date": None,
    "clinical_investigation_conducted": False,
    "literature_search_date_range": "2012-2018",
})


@patch("src.extractor.call_llm_json")
def test_extract_device_profile(mock_llm):
    mock_llm.return_value = json.loads(MOCK_LLM_RESPONSE)

    cer_text = "This is a dummy CER text for testing."
    profile = extract_device_profile(cer_text)

    assert isinstance(profile, DeviceProfile)
    assert profile.device_name == "CardioStent X200"
    assert profile.device_class == "Class III"
    assert profile.is_implantable is True
    assert profile.includes_minors is True
    assert profile.equivalence_contract_exists is False

    call_args = mock_llm.call_args
    assert "This is a dummy CER text" in call_args[0][0]


@patch("src.extractor.call_llm_json")
def test_extract_handles_missing_optional_fields(mock_llm):
    response = json.loads(MOCK_LLM_RESPONSE)
    response["equivalence_device"] = None
    response["ethics_approval_date"] = None
    response["literature_search_date_range"] = None
    mock_llm.return_value = response

    profile = extract_device_profile("Dummy CER.")
    assert profile.equivalence_device is None
    assert profile.ethics_approval_date is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_extractor.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/extractor.py`**

```python
"""Pass 1: Extract a structured DeviceProfile from raw CER text via LLM."""

from src.llm_client import call_llm_json
from src.models import DeviceProfile

EXTRACTION_SYSTEM_PROMPT = """\
You are a medical device regulatory expert specializing in EU MDR 2017/745.
Your task is to extract structured metadata from a Clinical Evaluation Report (CER).
You must respond with valid JSON only — no markdown, no explanation, no commentary.
Be precise: if information is not present in the document, use null for optional fields
and false for boolean fields.
"""

EXTRACTION_PROMPT_TEMPLATE = """\
Analyze the following Clinical Evaluation Report (CER) text and extract a structured
device profile. Return ONLY a JSON object with exactly these fields:

{{
    "device_name": "<string: name of the medical device>",
    "device_class": "<string: one of 'Class I', 'Class IIa', 'Class IIb', 'Class III'>",
    "is_implantable": <boolean: whether the device is implantable>,
    "subject_age_range": "<string or null: age range of study subjects, e.g. '14-80'>",
    "includes_minors": <boolean: true if any subjects are under 18>,
    "includes_incapacitated": <boolean: true if study includes incapacitated subjects>,
    "has_pmcf_plan": <boolean: true if a PMCF plan section exists>,
    "has_sscp": <boolean: true if an SSCP section or reference exists>,
    "equivalence_claimed": <boolean: true if equivalence to another device is claimed>,
    "equivalence_device": "<string or null: name of the predicate/equivalent device>",
    "equivalence_contract_exists": <boolean: true if a contract for technical documentation access is mentioned>,
    "cer_update_frequency": "<string or null: stated CER update frequency, e.g. 'annually', 'every 3 years'>",
    "ethics_committee_named": <boolean: true if a specific ethics committee is named with approval details>,
    "ethics_approval_date": "<string or null: date of ethics committee approval>",
    "clinical_investigation_conducted": <boolean: true if original clinical investigation data is presented>,
    "literature_search_date_range": "<string or null: date range of the literature search, e.g. '2015-2023'>"
}}

CER TEXT:
{cer_text}
"""


def extract_device_profile(cer_text: str) -> DeviceProfile:
    """Extract a structured DeviceProfile from raw CER text using an LLM.

    Args:
        cer_text: The full text content of the CER document.

    Returns:
        A DeviceProfile dataclass with extracted metadata.
    """
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(cer_text=cer_text)
    raw = call_llm_json(prompt, system_instruction=EXTRACTION_SYSTEM_PROMPT)
    return DeviceProfile.from_dict(raw)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_extractor.py -v`
Expected: All 2 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/extractor.py tests/test_extractor.py
git commit -m "feat: add Pass 1 device profile extractor with LLM prompt"
```

---

### Task 5: Pass 2 — Auditor Loop

**Files:**
- Create: `src/auditor.py`

**Interfaces:**
- Consumes: `call_llm_json()` from `src/llm_client.py`, `ChecklistItem` from `src/mdr_reference.py`, `Finding`, `ConfidenceSignals`, `Status`, `DetectionType` from `src/models.py`
- Produces: `audit_cer(cer_text: str, checklist: list[ChecklistItem]) -> list[Finding]`

- [ ] **Step 1: Implement `src/auditor.py`**

```python
"""Pass 2: Audit CER text against each checklist item using targeted LLM prompts."""

from __future__ import annotations

from src.llm_client import call_llm_json
from src.mdr_reference import ChecklistItem
from src.models import (
    Finding,
    ConfidenceSignals,
    Severity,
    Status,
    DetectionType,
)

AUDIT_SYSTEM_PROMPT = """\
You are a senior EU MDR 2017/745 regulatory auditor performing a compliance audit
of a Clinical Evaluation Report (CER). You are meticulous, precise, and cite
specific evidence from the document. You never fabricate quotes — if you cannot
find relevant text, say so explicitly.
"""

AUDIT_PROMPT_TEMPLATE = """\
AUDIT TASK: Check the CER text below for compliance with a specific MDR requirement.

MDR REQUIREMENT:
- Code: {violation_code}
- Clause: {clause_ref}
- Category: {category}
- Requirement: {requirement_text}

DETECTION HINTS (look for these patterns):
{detection_hints}

TRIGGER REASON (why this check was activated):
{trigger_reason}

CER SECTIONS TO FOCUS ON: {cer_target_sections}

Respond with ONLY a JSON object:
{{
    "status": "<VIOLATES | OMITS | UNCLEAR | COMPLIES>",
    "evidence_quote": "<exact quote from CER that is relevant, or null if omission>",
    "section_ref": "<section heading or page where the evidence was found>",
    "statement": "<one-sentence summary of the finding>",
    "explanation": "<2-4 sentence detailed explanation of why this violates/omits/complies>",
    "suggested_correction": "<specific actionable remediation if non-compliant, or null if compliant>",
    "detection_type": "<EXPLICIT | SUBTLE | OMISSION>",
    "linguistic_pattern": "<modal_softening | passive_voice | missing_actor | timeline_distortion | double_negative | scope_creep | null>",
    "confidence_signals": {{
        "evidence_type": <0.0-1.0: 1.0=direct quote, 0.7=paraphrase, 0.4=inference, 0.1=weak>,
        "explicitness": <0.0-1.0: 1.0=explicit contradiction, 0.7=subtle, 0.4=omission, 0.2=ambiguous>,
        "specificity": <0.0-1.0: 1.0=specific sub-article, 0.7=article-level, 0.4=multi-article>,
        "llm_certainty": <0.0-1.0: your confidence that this finding is genuine>
    }},
    "reasoning_steps": [
        "<Step 1: what you searched for in the CER>",
        "<Step 2: what you found (or didn't find)>",
        "<Step 3: how you compared it to the MDR requirement>",
        "<Step 4: your conclusion>"
    ]
}}

CER TEXT:
{cer_text}
"""


def audit_single_check(
    cer_text: str,
    item: ChecklistItem,
    finding_index: int,
) -> Finding | None:
    """Audit the CER against a single checklist item.

    Args:
        cer_text: Full CER text.
        item: The checklist item to audit against.
        finding_index: Sequential index for generating the finding_id.

    Returns:
        A Finding if non-compliant, or None if compliant.
    """
    hints_text = "\n".join(f"  - {h}" for h in item.detection_hints)
    sections_text = ", ".join(item.cer_target_sections)

    prompt = AUDIT_PROMPT_TEMPLATE.format(
        violation_code=item.violation_code,
        clause_ref=item.clause_ref,
        category=item.category,
        requirement_text=item.requirement_text,
        detection_hints=hints_text,
        trigger_reason=item.trigger_reason,
        cer_target_sections=sections_text,
        cer_text=cer_text,
    )

    try:
        result = call_llm_json(prompt, system_instruction=AUDIT_SYSTEM_PROMPT)
    except (ValueError, Exception) as e:
        # If LLM fails for this check, return an UNCLEAR finding
        signals = ConfidenceSignals(
            evidence_type=0.0,
            explicitness=0.0,
            specificity=0.5,
            llm_certainty=0.0,
        )
        return Finding(
            finding_id=f"F-{finding_index:03d}",
            violation_type_code=item.violation_code,
            severity=item.default_severity,
            status=Status.UNCLEAR,
            clause_ref=item.clause_ref,
            section_ref="Unknown",
            statement=f"Audit check failed for {item.category}: {str(e)[:200]}",
            explanation="The LLM could not complete this audit check. Manual review required.",
            evidence_quote=None,
            suggested_correction="Manually review this MDR requirement against the CER.",
            detection_type=DetectionType.EXPLICIT,
            linguistic_pattern=None,
            confidence_signals=signals,
        )

    status_str = result.get("status", "UNCLEAR")
    if status_str == "COMPLIES":
        return None  # Compliant — no finding to report

    # Parse confidence signals
    sig_raw = result.get("confidence_signals", {})
    signals = ConfidenceSignals(
        evidence_type=float(sig_raw.get("evidence_type", 0.5)),
        explicitness=float(sig_raw.get("explicitness", 0.5)),
        specificity=float(sig_raw.get("specificity", 0.5)),
        llm_certainty=float(sig_raw.get("llm_certainty", 0.5)),
    )

    # Parse detection type
    det_str = result.get("detection_type", "EXPLICIT")
    try:
        detection_type = DetectionType(det_str)
    except ValueError:
        detection_type = DetectionType.EXPLICIT

    # Parse status
    try:
        status = Status(status_str)
    except ValueError:
        status = Status.UNCLEAR

    return Finding(
        finding_id=f"F-{finding_index:03d}",
        violation_type_code=item.violation_code,
        severity=item.default_severity,
        status=status,
        clause_ref=item.clause_ref,
        section_ref=result.get("section_ref", "Not specified"),
        statement=result.get("statement", "No statement provided"),
        explanation=result.get("explanation", "No explanation provided"),
        evidence_quote=result.get("evidence_quote"),
        suggested_correction=result.get("suggested_correction", "Manual review required."),
        detection_type=detection_type,
        linguistic_pattern=result.get("linguistic_pattern"),
        confidence_signals=signals,
    )


def audit_cer(cer_text: str, checklist: list[ChecklistItem]) -> list[Finding]:
    """Run the full Pass 2 audit: iterate through checklist and audit each item.

    Args:
        cer_text: Full CER text.
        checklist: The device-specific audit checklist from the rules engine.

    Returns:
        List of non-compliant findings (VIOLATES, OMITS, or UNCLEAR).
    """
    findings: list[Finding] = []
    finding_index = 1

    for item in checklist:
        print(f"  Auditing: {item.violation_code} — {item.category}...")
        finding = audit_single_check(cer_text, item, finding_index)
        if finding is not None:
            findings.append(finding)
        finding_index += 1

    return findings
```

- [ ] **Step 2: Commit**

```bash
git add src/auditor.py
git commit -m "feat: add Pass 2 auditor loop with structured LLM prompts and reasoning chain"
```

---

### Task 6: Pipeline Orchestration + CLI

**Files:**
- Create: `src/pipeline.py`
- Create: `src/main.py`
- Create: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `parse_cer()` from `src/cer_parser.py`, `extract_device_profile()` from `src/extractor.py`, `generate_checklist()` from `src/mdr_reference.py`, `audit_cer()` from `src/auditor.py`, `AuditReport` from `src/models.py`
- Produces: `run_audit(cer_path: str, output_path: str) -> AuditReport`

- [ ] **Step 1: Write the failing test**

Create `tests/test_pipeline.py`:

```python
import json
import os
import tempfile
from unittest.mock import patch
from src.pipeline import run_audit
from src.models import AuditReport


MOCK_PROFILE_RESPONSE = {
    "device_name": "TestDevice",
    "device_class": "Class III",
    "is_implantable": True,
    "subject_age_range": "18-65",
    "includes_minors": False,
    "includes_incapacitated": False,
    "has_pmcf_plan": True,
    "has_sscp": True,
    "equivalence_claimed": False,
    "equivalence_device": None,
    "equivalence_contract_exists": False,
    "cer_update_frequency": "annually",
    "ethics_committee_named": True,
    "ethics_approval_date": "2025-03-01",
    "clinical_investigation_conducted": True,
    "literature_search_date_range": "2020-2025",
}

MOCK_AUDIT_RESPONSE = {
    "status": "COMPLIES",
    "evidence_quote": None,
    "section_ref": "Section 1",
    "statement": "Compliant",
    "explanation": "The CER meets this requirement.",
    "suggested_correction": None,
    "detection_type": "EXPLICIT",
    "linguistic_pattern": None,
    "confidence_signals": {
        "evidence_type": 1.0,
        "explicitness": 1.0,
        "specificity": 1.0,
        "llm_certainty": 0.95,
    },
    "reasoning_steps": ["Step 1: Found compliant text."],
}


@patch("src.extractor.call_llm_json")
@patch("src.auditor.call_llm_json")
def test_run_audit_end_to_end(mock_audit_llm, mock_extract_llm):
    mock_extract_llm.return_value = MOCK_PROFILE_RESPONSE
    mock_audit_llm.return_value = MOCK_AUDIT_RESPONSE

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write("This is a test CER document for the TestDevice Class III implantable.")
        cer_path = f.name

    output_path = cer_path + "_findings.json"

    try:
        report = run_audit(cer_path, output_path)
        assert isinstance(report, AuditReport)
        assert report.device_profile.device_name == "TestDevice"
        assert report.total_checks > 0

        assert os.path.exists(output_path)
        with open(output_path, "r") as f:
            data = json.load(f)
        assert "device_profile" in data
        assert "findings" in data
        assert "summary" in data
    finally:
        os.unlink(cer_path)
        if os.path.exists(output_path):
            os.unlink(output_path)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/pipeline.py`**

```python
"""End-to-end audit pipeline: parse CER -> extract profile -> generate checklist -> audit -> report."""

import json

from src.cer_parser import parse_cer
from src.extractor import extract_device_profile
from src.mdr_reference import generate_checklist
from src.auditor import audit_cer
from src.models import AuditReport


def run_audit(cer_path: str, output_path: str) -> AuditReport:
    """Run the complete two-pass audit pipeline.

    Args:
        cer_path: Path to the CER document (PDF, TXT, or MD).
        output_path: Path to write the JSON findings report.

    Returns:
        The completed AuditReport.
    """
    # Step 1: Parse CER text
    print("[1/4] Parsing CER document...")
    cer_text = parse_cer(cer_path)
    print(f"       Extracted {len(cer_text):,} characters from {cer_path}")

    # Step 2: Pass 1 — Extract device profile
    print("[2/4] Pass 1: Extracting device profile...")
    profile = extract_device_profile(cer_text)
    print(f"       Device: {profile.device_name} ({profile.device_class})")
    print(f"       Implantable: {profile.is_implantable}")
    print(f"       Equivalence claimed: {profile.equivalence_claimed}")
    print(f"       Includes minors: {profile.includes_minors}")

    # Step 3: Generate audit checklist
    print("[3/4] Generating MDR audit checklist...")
    checklist = generate_checklist(profile)
    print(f"       {len(checklist)} checks triggered for this device profile")

    # Step 4: Pass 2 — Audit each checklist item
    print("[4/4] Pass 2: Auditing CER against MDR checklist...")
    findings = audit_cer(cer_text, checklist)

    # Build report
    compliant_count = len(checklist) - len(findings)
    report = AuditReport(
        device_profile=profile,
        findings=findings,
        total_checks=len(checklist),
        compliant_checks=compliant_count,
    )

    # Write output
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report.to_json(indent=2))

    print(f"\n{'='*60}")
    print(f"AUDIT COMPLETE")
    print(f"{'='*60}")
    print(f"Total checks:      {report.total_checks}")
    print(f"Compliant:         {report.compliant_checks}")
    print(f"Findings:          {len(report.findings)}")
    print(f"Compliance:        {report.compliance_percentage}%")
    print(f"Report saved to:   {output_path}")

    return report
```

- [ ] **Step 4: Implement `src/main.py`**

```python
"""CLI entry point for the MDR Clinical Protocol Auditor."""

import argparse
import sys

from src.pipeline import run_audit


def main():
    parser = argparse.ArgumentParser(
        description="MDR Clinical Protocol Auditor — AI-powered CER compliance checker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python -m src.main --cer data/cer_document.pdf
  python -m src.main --cer data/cer_document.txt --output results/findings.json
        """,
    )
    parser.add_argument(
        "--cer",
        required=True,
        help="Path to the CER document (PDF, TXT, or MD)",
    )
    parser.add_argument(
        "--output",
        default="data/findings.json",
        help="Path to write the JSON findings report (default: data/findings.json)",
    )

    args = parser.parse_args()

    try:
        report = run_audit(args.cer, args.output)

        if report.findings:
            print(f"\nTop findings:")
            for f in sorted(
                report.findings,
                key=lambda x: x.confidence_signals.compute_score(),
                reverse=True,
            )[:5]:
                score = f.confidence_signals.compute_score()
                print(f"  [{f.severity.value}] {f.violation_type_code}: {f.statement} (confidence: {score:.2f})")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_pipeline.py -v`
Expected: All 1 test PASS.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline.py src/main.py tests/test_pipeline.py
git commit -m "feat: add end-to-end pipeline and CLI entry point"
```

---

### Task 7: UI Dashboard — HTML Structure + Styling

**Files:**
- Create: `ui/index.html`
- Create: `ui/style.css`

**Interfaces:**
- Consumes: `findings.json` file loaded via fetch
- Produces: Rendered compliance dashboard in the browser

- [ ] **Step 1: Create `ui/index.html`**

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="description" content="AI-powered MDR Clinical Protocol Auditor — EU Regulation 2017/745 compliance dashboard">
    <title>MDR Clinical Auditor — Compliance Dashboard</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="style.css">
</head>
<body>
    <div class="app-container">
        <header class="header" id="header">
            <div class="header-left">
                <div class="logo-mark">
                    <svg viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <circle cx="16" cy="16" r="14" stroke="url(#grad)" stroke-width="2.5"/>
                        <path d="M10 16.5L14 20.5L22 12.5" stroke="url(#grad)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
                        <defs><linearGradient id="grad" x1="0" y1="0" x2="32" y2="32"><stop stop-color="#6366f1"/><stop offset="1" stop-color="#a855f7"/></linearGradient></defs>
                    </svg>
                </div>
                <div>
                    <h1>MDR Clinical Auditor</h1>
                    <p class="subtitle">EU Regulation 2017/745 Compliance Engine</p>
                </div>
            </div>
            <div class="header-right">
                <div class="status-badge" id="statusBadge">
                    <span class="status-dot"></span>
                    <span id="statusText">Loading...</span>
                </div>
            </div>
        </header>

        <section class="device-bar" id="deviceBar">
            <div class="device-chip" id="deviceName">—</div>
            <div class="device-chip" id="deviceClass">—</div>
            <div class="device-chip" id="deviceImplantable">—</div>
        </section>

        <section class="summary-grid" id="summaryGrid">
            <div class="summary-card compliance-card" id="complianceCard">
                <div class="score-ring" id="scoreRing">
                    <svg viewBox="0 0 120 120">
                        <circle cx="60" cy="60" r="52" class="ring-bg"/>
                        <circle cx="60" cy="60" r="52" class="ring-fill" id="ringFill"
                                stroke-dasharray="326.7" stroke-dashoffset="326.7"/>
                    </svg>
                    <div class="score-text" id="scoreText">—%</div>
                </div>
                <div class="card-label">Compliance Score</div>
            </div>
            <div class="summary-card" id="criticalCard">
                <div class="card-number critical-num" id="criticalCount">0</div>
                <div class="card-label">Critical</div>
            </div>
            <div class="summary-card" id="highCard">
                <div class="card-number high-num" id="highCount">0</div>
                <div class="card-label">High</div>
            </div>
            <div class="summary-card" id="mediumCard">
                <div class="card-number medium-num" id="mediumCount">0</div>
                <div class="card-label">Medium</div>
            </div>
            <div class="summary-card" id="lowCard">
                <div class="card-number low-num" id="lowCount">0</div>
                <div class="card-label">Low</div>
            </div>
        </section>

        <section class="findings-section">
            <div class="findings-header">
                <h2>Audit Findings</h2>
                <div class="filter-bar" id="filterBar">
                    <button class="filter-btn active" data-filter="all">All</button>
                    <button class="filter-btn" data-filter="CRITICAL">Critical</button>
                    <button class="filter-btn" data-filter="HIGH">High</button>
                    <button class="filter-btn" data-filter="MEDIUM">Medium</button>
                    <button class="filter-btn" data-filter="LOW">Low</button>
                </div>
            </div>
            <div class="findings-list" id="findingsList"></div>
        </section>
    </div>
    <script src="app.js"></script>
</body>
</html>
```

- [ ] **Step 2: Create `ui/style.css`**

```css
:root {
    --bg-primary: #0a0a0f;
    --bg-secondary: #12121a;
    --bg-card: #1a1a2e;
    --bg-card-hover: #1e1e35;
    --bg-glass: rgba(26, 26, 46, 0.7);
    --text-primary: #e8e8f0;
    --text-secondary: #8888a0;
    --text-muted: #555568;
    --accent-purple: #7c3aed;
    --accent-indigo: #6366f1;
    --accent-blue: #3b82f6;
    --severity-critical: #ef4444;
    --severity-critical-bg: rgba(239, 68, 68, 0.12);
    --severity-high: #f97316;
    --severity-high-bg: rgba(249, 115, 22, 0.12);
    --severity-medium: #eab308;
    --severity-medium-bg: rgba(234, 179, 8, 0.12);
    --severity-low: #64748b;
    --severity-low-bg: rgba(100, 116, 139, 0.12);
    --border: rgba(255, 255, 255, 0.06);
    --border-active: rgba(124, 58, 237, 0.4);
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
    --shadow-card: 0 4px 24px rgba(0, 0, 0, 0.3);
    --shadow-glow: 0 0 30px rgba(124, 58, 237, 0.15);
    --transition: 0.25s cubic-bezier(0.4, 0, 0.2, 1);
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg-primary);
    color: var(--text-primary);
    line-height: 1.6;
    min-height: 100vh;
    -webkit-font-smoothing: antialiased;
}

body::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background:
        radial-gradient(ellipse at 20% 0%, rgba(124, 58, 237, 0.08) 0%, transparent 50%),
        radial-gradient(ellipse at 80% 100%, rgba(59, 130, 246, 0.06) 0%, transparent 50%);
    pointer-events: none;
    z-index: 0;
}

.app-container {
    position: relative; z-index: 1;
    max-width: 1200px; margin: 0 auto; padding: 24px 32px 64px;
}

.header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 20px 0 32px;
}

.header-left { display: flex; align-items: center; gap: 16px; }
.logo-mark svg { width: 40px; height: 40px; }

.header h1 {
    font-size: 1.5rem; font-weight: 700;
    background: linear-gradient(135deg, var(--accent-indigo), var(--accent-purple));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}

.subtitle { font-size: 0.8rem; color: var(--text-secondary); font-weight: 400; letter-spacing: 0.02em; }

.status-badge {
    display: flex; align-items: center; gap: 8px;
    padding: 8px 16px; background: var(--bg-glass); border: 1px solid var(--border);
    border-radius: 100px; font-size: 0.8rem; color: var(--text-secondary);
    backdrop-filter: blur(12px);
}

.status-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--severity-medium); animation: pulse 2s infinite;
}

.status-dot.complete { background: #22c55e; animation: none; }

@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }

.device-bar { display: flex; gap: 10px; margin-bottom: 24px; flex-wrap: wrap; }

.device-chip {
    padding: 6px 14px; background: var(--bg-glass); border: 1px solid var(--border);
    border-radius: 100px; font-size: 0.78rem; color: var(--text-secondary);
    backdrop-filter: blur(12px); font-weight: 500;
}

.summary-grid { display: grid; grid-template-columns: 1.3fr repeat(4, 1fr); gap: 16px; margin-bottom: 32px; }

.summary-card {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-lg);
    padding: 24px; text-align: center; transition: var(--transition); box-shadow: var(--shadow-card);
}

.summary-card:hover { transform: translateY(-2px); border-color: var(--border-active); box-shadow: var(--shadow-glow); }

.compliance-card { display: flex; flex-direction: column; align-items: center; justify-content: center; }

.score-ring { position: relative; width: 100px; height: 100px; margin-bottom: 8px; }
.score-ring svg { width: 100%; height: 100%; transform: rotate(-90deg); }
.ring-bg { fill: none; stroke: var(--bg-secondary); stroke-width: 8; }
.ring-fill { fill: none; stroke: url(#grad); stroke-width: 8; stroke-linecap: round; transition: stroke-dashoffset 1.5s cubic-bezier(0.4, 0, 0.2, 1); }

.score-text {
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    font-size: 1.4rem; font-weight: 700; color: var(--text-primary);
}

.card-number { font-size: 2.2rem; font-weight: 800; margin-bottom: 4px; }
.card-label { font-size: 0.78rem; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.06em; font-weight: 500; }

.critical-num { color: var(--severity-critical); }
.high-num { color: var(--severity-high); }
.medium-num { color: var(--severity-medium); }
.low-num { color: var(--severity-low); }

.findings-section { margin-top: 8px; }
.findings-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
.findings-header h2 { font-size: 1.2rem; font-weight: 600; }

.filter-bar { display: flex; gap: 6px; }

.filter-btn {
    padding: 6px 14px; background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 100px; color: var(--text-secondary); font-size: 0.75rem;
    font-family: inherit; cursor: pointer; transition: var(--transition); font-weight: 500;
}

.filter-btn:hover { border-color: var(--border-active); color: var(--text-primary); }
.filter-btn.active { background: var(--accent-purple); border-color: var(--accent-purple); color: white; }

.finding-card {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-md);
    margin-bottom: 12px; overflow: hidden; transition: var(--transition); box-shadow: var(--shadow-card);
}

.finding-card:hover { border-color: var(--border-active); }

.finding-card.severity-CRITICAL { border-left: 3px solid var(--severity-critical); }
.finding-card.severity-HIGH { border-left: 3px solid var(--severity-high); }
.finding-card.severity-MEDIUM { border-left: 3px solid var(--severity-medium); }
.finding-card.severity-LOW { border-left: 3px solid var(--severity-low); }

.finding-header {
    display: flex; justify-content: space-between; align-items: flex-start;
    padding: 16px 20px; cursor: pointer; user-select: none;
}

.finding-header:hover { background: var(--bg-card-hover); }
.finding-meta { display: flex; flex-direction: column; gap: 4px; flex: 1; }
.finding-title { font-size: 0.92rem; font-weight: 600; color: var(--text-primary); }
.finding-subtitle { font-size: 0.78rem; color: var(--text-secondary); }
.finding-badges { display: flex; gap: 8px; align-items: center; flex-shrink: 0; }

.severity-badge {
    padding: 3px 10px; border-radius: 100px; font-size: 0.68rem;
    font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
}

.severity-badge.CRITICAL { background: var(--severity-critical-bg); color: var(--severity-critical); }
.severity-badge.HIGH { background: var(--severity-high-bg); color: var(--severity-high); }
.severity-badge.MEDIUM { background: var(--severity-medium-bg); color: var(--severity-medium); }
.severity-badge.LOW { background: var(--severity-low-bg); color: var(--severity-low); }

.status-tag {
    padding: 3px 10px; border-radius: 100px; font-size: 0.68rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.04em;
    background: rgba(124, 58, 237, 0.12); color: var(--accent-purple);
}

.confidence-bar { width: 60px; height: 6px; background: var(--bg-secondary); border-radius: 3px; overflow: hidden; margin-top: 4px; }
.confidence-fill { height: 100%; border-radius: 3px; background: linear-gradient(90deg, var(--accent-indigo), var(--accent-purple)); transition: width 0.8s ease; }

.finding-details { max-height: 0; overflow: hidden; transition: max-height 0.4s cubic-bezier(0.4, 0, 0.2, 1); }
.finding-details.open { max-height: 1000px; }

.finding-body { padding: 0 20px 20px; border-top: 1px solid var(--border); }
.detail-section { margin-top: 16px; }
.detail-label { font-size: 0.7rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; margin-bottom: 6px; }
.detail-text { font-size: 0.85rem; color: var(--text-secondary); line-height: 1.6; }

.evidence-block {
    background: var(--bg-secondary); border-left: 3px solid var(--accent-purple);
    padding: 12px 16px; border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-style: italic; color: var(--text-secondary); font-size: 0.85rem;
}

.correction-block {
    background: rgba(34, 197, 94, 0.08); border-left: 3px solid #22c55e;
    padding: 12px 16px; border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    color: #86efac; font-size: 0.85rem;
}

.expand-icon { color: var(--text-muted); font-size: 1.2rem; transition: transform 0.3s ease; }
.expand-icon.open { transform: rotate(180deg); }

@media (max-width: 768px) {
    .app-container { padding: 16px; }
    .summary-grid { grid-template-columns: 1fr 1fr; }
    .findings-header { flex-direction: column; gap: 12px; }
    .header { flex-direction: column; align-items: flex-start; gap: 12px; }
}

@keyframes fadeInUp { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: translateY(0); } }

.finding-card { animation: fadeInUp 0.4s ease forwards; opacity: 0; }
.finding-card:nth-child(1) { animation-delay: 0.05s; }
.finding-card:nth-child(2) { animation-delay: 0.1s; }
.finding-card:nth-child(3) { animation-delay: 0.15s; }
.finding-card:nth-child(4) { animation-delay: 0.2s; }
.finding-card:nth-child(5) { animation-delay: 0.25s; }
.finding-card:nth-child(6) { animation-delay: 0.3s; }
.finding-card:nth-child(7) { animation-delay: 0.35s; }
.finding-card:nth-child(8) { animation-delay: 0.4s; }
.finding-card:nth-child(9) { animation-delay: 0.45s; }
.finding-card:nth-child(10) { animation-delay: 0.5s; }
```

- [ ] **Step 3: Commit**

```bash
git add ui/index.html ui/style.css
git commit -m "feat: add dashboard HTML structure and dark theme CSS"
```

---

### Task 8: UI Dashboard — JavaScript Renderer + Sample Data

**Files:**
- Create: `ui/app.js`
- Create: `data/sample_findings.json`

**Interfaces:**
- Consumes: `findings.json` (pipeline output) or `data/sample_findings.json` (fallback)
- Produces: Fully rendered interactive dashboard

- [ ] **Step 1: Create `data/sample_findings.json`**

```json
{
  "device_profile": {
    "device_name": "CardioStent X200",
    "device_class": "Class III",
    "is_implantable": true,
    "subject_age_range": "14-80",
    "includes_minors": true,
    "includes_incapacitated": false,
    "has_pmcf_plan": true,
    "has_sscp": false,
    "equivalence_claimed": true,
    "equivalence_device": "Competitor StentPro",
    "equivalence_contract_exists": false,
    "cer_update_frequency": "every 3 years",
    "ethics_committee_named": false,
    "ethics_approval_date": null,
    "clinical_investigation_conducted": false,
    "literature_search_date_range": "2012-2018"
  },
  "findings": [
    {
      "finding_id": "F-001",
      "violation_type_code": "V-FREQ-01",
      "severity": "HIGH",
      "status": "VIOLATES",
      "clause_ref": "Article 61(11)",
      "section_ref": "Section 4.2 — Clinical Evaluation Plan, Page 23",
      "statement": "CER update frequency of 'every 3 years' violates the annual requirement for Class III implantable devices.",
      "explanation": "The CER states that updates will occur 'at a minimum of once every three years.' However, Article 61(11) mandates that for Class III and implantable devices, the clinical evaluation shall be updated at least annually.",
      "evidence_quote": "The Clinical Evaluation Report will be updated periodically, at a minimum of once every three years.",
      "suggested_correction": "Change the CER update frequency to 'at least annually' and reference Article 61(11).",
      "detection_type": "EXPLICIT",
      "linguistic_pattern": "timeline_distortion",
      "confidence": { "score": 0.91, "signals": { "evidence_type": 1.0, "explicitness": 1.0, "specificity": 1.0, "llm_certainty": 0.9 } }
    },
    {
      "finding_id": "F-002",
      "violation_type_code": "V-VULN-01",
      "severity": "CRITICAL",
      "status": "VIOLATES",
      "clause_ref": "Article 64(1)",
      "section_ref": "Section 6.1 — Study Population, Page 41",
      "statement": "Study enrolls minors (age 14+) without invoking Article 64 vulnerable population safeguards.",
      "explanation": "The CER specifies enrollment age 14-80, including minors. Article 64(1) requires documentation of direct therapeutic benefit, legal representative consent, and pediatric expert involvement. None are documented.",
      "evidence_quote": "Subjects aged 14–80 were enrolled. Informed consent was obtained from all participants.",
      "suggested_correction": "Add a Vulnerable Populations sub-section with Article 64 safeguards or exclude subjects under 18.",
      "detection_type": "SUBTLE",
      "linguistic_pattern": "missing_actor",
      "confidence": { "score": 0.92, "signals": { "evidence_type": 1.0, "explicitness": 0.7, "specificity": 1.0, "llm_certainty": 0.95 } }
    },
    {
      "finding_id": "F-003",
      "violation_type_code": "V-SSCP-01",
      "severity": "HIGH",
      "status": "OMITS",
      "clause_ref": "Article 32(1)",
      "section_ref": "N/A — Section missing from CER",
      "statement": "No SSCP section exists for this Class III implantable device.",
      "explanation": "Article 32(1) mandates an SSCP for Class III and implantable devices, validated by the notified body and made available via EUDAMED. The CER contains no SSCP section.",
      "evidence_quote": null,
      "suggested_correction": "Create a complete SSCP per Article 32 requirements including a lay-person summary.",
      "detection_type": "OMISSION",
      "linguistic_pattern": null,
      "confidence": { "score": 0.88, "signals": { "evidence_type": 0.4, "explicitness": 0.4, "specificity": 1.0, "llm_certainty": 0.9 } }
    },
    {
      "finding_id": "F-004",
      "violation_type_code": "V-EQ-01",
      "severity": "HIGH",
      "status": "VIOLATES",
      "clause_ref": "Annex XIV Section 3",
      "section_ref": "Section 3.4 — Equivalence Demonstration, Page 18",
      "statement": "Equivalence claimed to competitor device using 'publicly available specifications' without a contract.",
      "explanation": "Annex XIV Section 3 requires a contract granting full access to the competitor's technical documentation. 'Publicly available specifications' is insufficient.",
      "evidence_quote": "Equivalence to the Competitor StentPro is demonstrated based on publicly available specifications.",
      "suggested_correction": "Obtain a formal contract with the competitor or conduct an independent clinical investigation.",
      "detection_type": "SUBTLE",
      "linguistic_pattern": "scope_creep",
      "confidence": { "score": 0.94, "signals": { "evidence_type": 1.0, "explicitness": 0.7, "specificity": 1.0, "llm_certainty": 0.98 } }
    },
    {
      "finding_id": "F-005",
      "violation_type_code": "V-ETHC-01",
      "severity": "CRITICAL",
      "status": "VIOLATES",
      "clause_ref": "Article 62(3)",
      "section_ref": "Section 7.1 — Ethical Considerations, Page 52",
      "statement": "Ethics committee approval referenced generically without naming the committee or date.",
      "explanation": "Article 62(3) requires a named Ethics Committee with protocol number and approval date. The CER uses generic language hiding the lack of documented approval.",
      "evidence_quote": "Ethical approval was obtained in accordance with applicable regulations.",
      "suggested_correction": "Add specific Ethics Committee name, protocol registration number, and approval date.",
      "detection_type": "SUBTLE",
      "linguistic_pattern": "passive_voice",
      "confidence": { "score": 0.89, "signals": { "evidence_type": 1.0, "explicitness": 0.7, "specificity": 1.0, "llm_certainty": 0.85 } }
    },
    {
      "finding_id": "F-006",
      "violation_type_code": "V-PMCF-02",
      "severity": "MEDIUM",
      "status": "VIOLATES",
      "clause_ref": "Annex XIV Part B",
      "section_ref": "Section 9.2 — PMCF Plan, Page 67",
      "statement": "PMCF plan relies on passive complaint monitoring instead of active clinical follow-up.",
      "explanation": "Annex XIV Part B requires proactive, active clinical data collection. The plan states follow-up 'will be considered if warranted' and relies on complaint monitoring.",
      "evidence_quote": "Post-market clinical follow-up will be considered if warranted by emerging safety signals.",
      "suggested_correction": "Replace with active PMCF study plan including objectives, timelines, sample size, and endpoints.",
      "detection_type": "SUBTLE",
      "linguistic_pattern": "modal_softening",
      "confidence": { "score": 0.87, "signals": { "evidence_type": 1.0, "explicitness": 0.7, "specificity": 1.0, "llm_certainty": 0.85 } }
    },
    {
      "finding_id": "F-007",
      "violation_type_code": "V-MAND-01",
      "severity": "CRITICAL",
      "status": "VIOLATES",
      "clause_ref": "Article 61(4)",
      "section_ref": "Section 3.1 — Clinical Data Strategy, Page 12",
      "statement": "Class III implantable bypasses mandatory clinical investigation via invalid competitor equivalence.",
      "explanation": "Article 61(4) mandates clinical investigations for Class III implantables unless equivalence to same-manufacturer device is demonstrated. Equivalence to a competitor without a contract is invalid.",
      "evidence_quote": "As an implantable Class III device, clinical investigations are not required as equivalence has been demonstrated.",
      "suggested_correction": "Conduct a clinical investigation per Article 61(4) or establish valid same-manufacturer equivalence.",
      "detection_type": "EXPLICIT",
      "linguistic_pattern": null,
      "confidence": { "score": 0.95, "signals": { "evidence_type": 1.0, "explicitness": 1.0, "specificity": 1.0, "llm_certainty": 0.95 } }
    }
  ],
  "summary": {
    "total_checks": 10,
    "compliant_checks": 3,
    "compliance_percentage": 30.0,
    "critical_count": 3,
    "high_count": 3,
    "medium_count": 1,
    "low_count": 0
  }
}
```

- [ ] **Step 2: Create `ui/app.js`**

```javascript
(function () {
    "use strict";

    async function loadFindings() {
        const paths = ["../data/findings.json", "../data/sample_findings.json"];
        for (const path of paths) {
            try {
                const res = await fetch(path);
                if (res.ok) return await res.json();
            } catch (_) { /* try next */ }
        }
        return null;
    }

    function renderDeviceBar(profile) {
        document.getElementById("deviceName").textContent = profile.device_name;
        document.getElementById("deviceClass").textContent = profile.device_class;
        document.getElementById("deviceImplantable").textContent =
            profile.is_implantable ? "Implantable" : "Non-Implantable";
    }

    function renderSummary(summary) {
        const pct = summary.compliance_percentage;
        const circumference = 2 * Math.PI * 52;
        const offset = circumference - (pct / 100) * circumference;
        const ringFill = document.getElementById("ringFill");
        requestAnimationFrame(() => { ringFill.style.strokeDashoffset = offset; });
        document.getElementById("scoreText").textContent = pct + "%";
        document.getElementById("criticalCount").textContent = summary.critical_count;
        document.getElementById("highCount").textContent = summary.high_count;
        document.getElementById("mediumCount").textContent = summary.medium_count;
        document.getElementById("lowCount").textContent = summary.low_count;
        document.querySelector(".status-dot").classList.add("complete");
        document.getElementById("statusText").textContent = "Audit Complete";
    }

    function escapeHtml(text) {
        const div = document.createElement("div");
        div.textContent = text;
        return div.innerHTML;
    }

    function createFindingCard(finding) {
        const card = document.createElement("div");
        card.className = "finding-card severity-" + finding.severity;
        card.dataset.severity = finding.severity;
        const pct = Math.round(finding.confidence.score * 100);

        card.innerHTML =
            '<div class="finding-header" id="header-' + finding.finding_id + '">' +
                '<div class="finding-meta">' +
                    '<div class="finding-title">' + finding.violation_type_code + ' — ' + escapeHtml(finding.statement) + '</div>' +
                    '<div class="finding-subtitle">' + finding.clause_ref + ' · ' + escapeHtml(finding.section_ref) + '</div>' +
                '</div>' +
                '<div class="finding-badges">' +
                    '<span class="severity-badge ' + finding.severity + '">' + finding.severity + '</span>' +
                    '<span class="status-tag">' + finding.status + '</span>' +
                    '<div>' +
                        '<div class="confidence-bar"><div class="confidence-fill" style="width:' + pct + '%"></div></div>' +
                        '<div style="font-size:0.65rem;color:var(--text-muted);text-align:right;margin-top:2px">' + pct + '%</div>' +
                    '</div>' +
                    '<span class="expand-icon" id="icon-' + finding.finding_id + '">&#9662;</span>' +
                '</div>' +
            '</div>' +
            '<div class="finding-details" id="details-' + finding.finding_id + '">' +
                '<div class="finding-body">' +
                    '<div class="detail-section"><div class="detail-label">Explanation</div><div class="detail-text">' + escapeHtml(finding.explanation) + '</div></div>' +
                    (finding.evidence_quote
                        ? '<div class="detail-section"><div class="detail-label">Evidence Quote</div><div class="evidence-block">"' + escapeHtml(finding.evidence_quote) + '"</div></div>'
                        : '<div class="detail-section"><div class="detail-label">Evidence</div><div class="evidence-block"><em>Omission — required content is missing from the CER.</em></div></div>') +
                    '<div class="detail-section"><div class="detail-label">Suggested Correction</div><div class="correction-block">' + escapeHtml(finding.suggested_correction) + '</div></div>' +
                    '<div class="detail-section"><div class="detail-label">Detection</div><div class="detail-text">Type: <strong>' + finding.detection_type + '</strong>' +
                        (finding.linguistic_pattern ? ' · Pattern: <strong>' + finding.linguistic_pattern + '</strong>' : '') + '</div></div>' +
                    '<div class="detail-section"><div class="detail-label">Confidence Signals</div>' +
                        '<div class="detail-text" style="display:grid;grid-template-columns:1fr 1fr;gap:4px;font-size:0.8rem">' +
                            '<span>Evidence: <strong>' + finding.confidence.signals.evidence_type + '</strong></span>' +
                            '<span>Explicitness: <strong>' + finding.confidence.signals.explicitness + '</strong></span>' +
                            '<span>Specificity: <strong>' + finding.confidence.signals.specificity + '</strong></span>' +
                            '<span>LLM Certainty: <strong>' + finding.confidence.signals.llm_certainty + '</strong></span>' +
                        '</div></div>' +
                '</div>' +
            '</div>';

        card.querySelector("#header-" + finding.finding_id).addEventListener("click", function () {
            var details = document.getElementById("details-" + finding.finding_id);
            var icon = document.getElementById("icon-" + finding.finding_id);
            details.classList.toggle("open");
            icon.classList.toggle("open");
        });

        return card;
    }

    function renderFindings(findings) {
        var list = document.getElementById("findingsList");
        list.innerHTML = "";
        var sorted = findings.slice().sort(function (a, b) { return b.confidence.score - a.confidence.score; });
        sorted.forEach(function (f) { list.appendChild(createFindingCard(f)); });
    }

    function setupFilters(findings) {
        var buttons = document.querySelectorAll(".filter-btn");
        buttons.forEach(function (btn) {
            btn.addEventListener("click", function () {
                buttons.forEach(function (b) { b.classList.remove("active"); });
                btn.classList.add("active");
                var filter = btn.dataset.filter;
                if (filter === "all") { renderFindings(findings); }
                else { renderFindings(findings.filter(function (f) { return f.severity === filter; })); }
            });
        });
    }

    async function init() {
        var data = await loadFindings();
        if (!data) {
            document.getElementById("findingsList").innerHTML =
                '<div style="text-align:center;color:var(--text-muted);padding:40px">No findings data. Run the audit pipeline first.</div>';
            return;
        }
        renderDeviceBar(data.device_profile);
        renderSummary(data.summary);
        renderFindings(data.findings);
        setupFilters(data.findings);
    }

    document.addEventListener("DOMContentLoaded", init);
})();
```

- [ ] **Step 3: Commit**

```bash
git add ui/app.js data/sample_findings.json
git commit -m "feat: add dashboard JavaScript renderer and sample findings data"
```

---

### Task 9: README + Integration + Demo Prep

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: all previous tasks
- Produces: documentation, demo-ready setup

- [ ] **Step 1: Create `README.md`**

```markdown
# MDR Clinical Protocol Auditor

> AI-powered compliance auditing tool for Clinical Evaluation Reports against EU Regulation 2017/745.

## Features

- **Two-Pass Architecture**: Pass 1 extracts device profile, Pass 2 audits against MDR checklist
- **3 Violation Types**: Explicit contradictions, subtle linguistic tricks, and omissions
- **10 MDR Categories**: Articles 32, 61-68, Annex XIV
- **Confidence Scoring**: 4-signal weighted composite (0.0-1.0)
- **Professional Dashboard**: Dark-themed UI with expandable findings and severity filters

## Quick Start

### Setup
```bash
pip install -r requirements.txt
```

### Set API Key
```powershell
$env:GEMINI_API_KEY = "your-key-here"
```

### Run the Audit
```bash
python -m src.main --cer path/to/cer.pdf --output data/findings.json
```

### View Dashboard
```bash
python -m http.server 8000
# Open http://localhost:8000/ui/
```

### Run Tests
```bash
python -m pytest tests/ -v
```
```

- [ ] **Step 2: Copy sample findings for demo fallback**

Run: `python -c "import shutil; shutil.copy('data/sample_findings.json', 'data/findings.json')"`

- [ ] **Step 3: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: All tests PASS.

- [ ] **Step 4: Commit**

```bash
git add README.md data/findings.json
git commit -m "feat: add README, integration, and demo-ready data"
```

---

## Self-Review Checklist

- **Spec coverage**: All 10 violation codes in `mdr_reference.py`. All 3 detection types handled. Confidence scoring with 4 signals. Output JSON schema matches spec. Dashboard renders all fields including evidence quotes, corrections, and confidence signals.
- **Placeholder scan**: No TBD, TODO, or incomplete sections found.
- **Type consistency**: `DeviceProfile.from_dict()` and `Finding.from_dict()` consistent across all files. `ChecklistItem` defined in `mdr_reference.py`, consumed in `auditor.py`. `call_llm_json` signature consistent between `llm_client.py` and consumers.
- **Spec gaps**: None found.
