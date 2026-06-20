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
