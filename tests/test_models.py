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
