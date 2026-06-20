# MDR Clinical Protocol Auditor — Design Specification

**Date:** 2026-06-20
**Project:** IgniteNLP
**Constraint:** 5-hour hackathon build

## 1. Problem Statement

Build an AI-powered tool that audits a Clinical Evaluation Report (CER) against EU Regulation 2017/745 (MDR) and detects three violation types:

1. **EXPLICIT** — statements that directly contradict MDR articles
2. **SUBTLE** — wording that is misleading, incomplete, or contextually wrong
3. **OMISSIONS** — required MDR elements that are missing entirely

Target MDR articles: 32, 61–68, Annex XIV, Annex XV.

## 2. Architecture: Two-Pass Checklist Audit

**Pass 1 (Structural Extraction):** An LLM reads the CER and extracts a structured device profile JSON (device class, implantable status, subject demographics, presence/absence of key sections like PMCF and SSCP).

**Pass 2 (Targeted Audit):** A deterministic rules engine maps the device profile to the specific MDR articles that apply. For each triggered rule, the LLM receives the relevant CER section + the exact MDR clause and audits for contradictions, softened language, and completeness.

This architecture catches omissions (checklist items with no matching CER section), explicit violations (direct contradictions found by the LLM), and subtle violations (linguistic tricks detected by focused prompts).

## 3. Violation Taxonomy

| Code | Category | MDR Reference | Detection Hint |
|:---|:---|:---|:---|
| V-FREQ-01 | CER Update Frequency | Art 61(11) | "periodically", "as needed", wrong year count for Class III |
| V-MAND-01 | Mandatory Trial Skipped | Art 61(4)(a) | Class III/implantable + no study data + competitor equivalence |
| V-EQ-01 | Equivalence Invalid | Annex XIV §3 | "publicly available", missing comparison pillar, no contract |
| V-PMCF-01 | PMCF Omission | Annex XIV Part B | Structural absence of PMCF section |
| V-PMCF-02 | PMCF Insufficiency | Annex XIV Part B | "if warranted", passive monitoring, no endpoints |
| V-SSCP-01 | SSCP Omission | Art 32(1) | Class III/implantable with no SSCP section |
| V-CONS-01 | Informed Consent Gap | Art 63 | Missing "prior to", no withdrawal rights disclosure |
| V-VULN-01 | Vulnerable Populations | Art 64–68 | Age range includes minors, no specialized consent |
| V-ETHC-01 | Ethics Committee Missing | Art 62(3) | No committee name, no protocol number, no date |
| V-RISK-01 | Risk-Benefit Hand-Wave | Art 62(1) | "considered favorable" without quantitative data |

## 4. Severity Framework

| Level | Threshold |
|:---|:---|
| CRITICAL | Direct patient safety threat, ethical breach, or legal misrepresentation |
| HIGH | Systemic non-conformity causing Notified Body rejection |
| MEDIUM | Process gap or missing methodology detail |
| LOW | Ambiguous phrasing or administrative oversight |

Omissions and contradictions are placed on the same scale based on regulatory impact.

## 5. Confidence Scoring

```
confidence = (0.35 × evidence_type) + (0.25 × explicitness) + (0.25 × specificity) + (0.15 × llm_certainty)
```

| Range | Label |
|:---|:---|
| 0.85–1.0 | CONFIRMED |
| 0.65–0.84 | LIKELY |
| 0.40–0.64 | POSSIBLE |
| 0.00–0.39 | UNCERTAIN |

## 6. Output Schema

Each finding is a JSON object with: `finding_id`, `violation_type_code`, `severity`, `status` (VIOLATES/OMITS/UNCLEAR), `clause_ref`, `section_ref`, `statement`, `explanation`, `evidence_quote`, `suggested_correction`, `detection_type`, `linguistic_pattern`, `confidence` (score + 4 signals).

## 7. UI

Single-page HTML dashboard with dark theme: compliance score ring, severity breakdown bar, scrollable finding cards with expandable reasoning chains and highlighted evidence quotes.

## 8. Tech Stack

- Python 3.10+ for backend
- Gemini API (google-generativeai) for LLM calls
- PyPDF2 / pdfplumber for PDF text extraction
- Vanilla HTML/CSS/JS for the dashboard UI
- No frameworks, no vector databases

## 9. Risk Mitigations

1. Scanned PDF → OCR fallback with pytesseract
2. API timeout during demo → pre-cache findings JSON
3. LLM hallucinations → confidence scoring filters low-quality findings
4. Missed violations → checklist guarantees coverage of all 10 categories
5. Timeline overrun → build UI first with mock data, integrate last
