"""Messy Multi-Format Enterprise Benchmark v2 (30 docs, 12 queries, 5 formats).

Exercises binary OOXML `.docx`, multi-sheet `.xlsx`, `.csv`, multi-page FlateDecode `.pdf`,
and noisy `.md` documents extracted through `extract_bytes_document` and evaluated end-to-end
inside `LargeIOService` with `use_transducer=False` (0 LLM tokens).
"""

from __future__ import annotations

import asyncio
import io
import statistics
import tempfile
import time
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.reasoning.quantitative_conflicts import (
    AcceptanceTolerancePolicy,
    ConflictClassification,
)
from hbllm.serving.document_extractors import extract_bytes_document
from hbllm.serving.large_io_service import LargeIOService


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _build_docx_bytes(
    *,
    heading: str,
    paragraphs: tuple[str, ...],
    table_rows: tuple[tuple[str, ...], ...] = (),
) -> bytes:
    """Build a valid OOXML `.docx` ZIP archive with heading, paragraphs, and optional table."""
    body_parts: list[str] = [
        '<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>'
        f"<w:r><w:t>{_xml_escape(heading)}</w:t></w:r></w:p>"
    ]
    for para in paragraphs:
        body_parts.append(f"<w:p><w:r><w:t>{_xml_escape(para)}</w:t></w:r></w:p>")
    if table_rows:
        tr_parts: list[str] = []
        for row in table_rows:
            tc_parts = [
                f"<w:tc><w:p><w:r><w:t>{_xml_escape(cell)}</w:t></w:r></w:p></w:tc>" for cell in row
            ]
            tr_parts.append("<w:tr>" + "".join(tc_parts) + "</w:tr>")
        body_parts.append("<w:tbl>" + "".join(tr_parts) + "</w:tbl>")

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _build_xlsx_bytes(*, sheets: dict[str, tuple[tuple[str, ...], ...]]) -> bytes:
    """Build a valid multi-sheet OOXML `.xlsx` archive using sharedStrings."""
    shared_strings: list[str] = []
    ss_index: dict[str, int] = {}

    def _intern(val: str) -> int:
        if val not in ss_index:
            ss_index[val] = len(shared_strings)
            shared_strings.append(val)
        return ss_index[val]

    sheet_entries: list[str] = []
    rel_entries: list[str] = []
    sheet_files: dict[str, str] = {}

    for idx, (sheet_name, rows) in enumerate(sheets.items(), start=1):
        rid = f"rId{idx}"
        sheet_entries.append(
            f'<sheet name="{_xml_escape(sheet_name)}" sheetId="{idx}" r:id="{rid}"/>'
        )
        rel_entries.append(f'<Relationship Id="{rid}" Target="worksheets/sheet{idx}.xml"/>')
        row_xml_parts: list[str] = []
        for r_idx, row in enumerate(rows, start=1):
            cell_xml_parts: list[str] = []
            for c_idx, val in enumerate(row):
                col_letter = chr(ord("A") + c_idx)
                s_idx = _intern(val)
                cell_xml_parts.append(f'<c r="{col_letter}{r_idx}" t="s"><v>{s_idx}</v></c>')
            row_xml_parts.append(f'<row r="{r_idx}">{"".join(cell_xml_parts)}</row>')
        sheet_files[f"xl/worksheets/sheet{idx}.xml"] = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{''.join(row_xml_parts)}</sheetData></worksheet>"
        )

    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{''.join(sheet_entries)}</sheets></workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(rel_entries)}</Relationships>"
    )
    ss_items = "".join(f"<si><t>{_xml_escape(s)}</t></si>" for s in shared_strings)
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">{ss_items}</sst>'
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        for path_in_zip, xml_body in sheet_files.items():
            zf.writestr(path_in_zip, xml_body)
    return buf.getvalue()


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_multipage_pdf_bytes(*pages: str) -> bytes:
    """Build a valid multi-page FlateDecode PDF containing one stream object per page."""
    chunks: list[bytes] = [b"%PDF-1.4\n"]
    for idx, page_text in enumerate(pages, start=1):
        stream = zlib.compress(f"BT ({_pdf_escape(page_text)}) Tj ET".encode("latin-1", "replace"))
        chunks.append(
            f"{idx} 0 obj << /Length {len(stream)} /Filter /FlateDecode >>\nstream\n".encode()
            + stream
            + b"\nendstream endobj\n"
        )
    chunks.append(b"%%EOF")
    return b"".join(chunks)


@dataclass(frozen=True)
class _MessyDocSpec:
    doc_id: str
    filename: str
    content_type: str
    raw_bytes: bytes
    revision_id: str = "rev-1"
    doc_lineage_id: str = ""
    effective_from: str = "2026-01-15"
    effective_until: str | None = None
    approval_status: str = "approved"
    supersedes_doc_id: str | None = None
    amends_doc_id: str | None = None
    amended_clauses: tuple[str, ...] = ()


def _build_30_messy_documents() -> list[_MessyDocSpec]:
    """Construct 30 deterministic documents across .docx, .xlsx, .csv, .pdf, and .md.

    Base/superseded documents appear before superseding/amending/referencing documents so
    `doc_ids_in_collection` includes predecessors during incremental claim indexing.
    """
    docs: list[_MessyDocSpec] = [
        # 1. Superseded .docx foundation concrete spec (35 MPa)
        _MessyDocSpec(
            doc_id="SPEC-001",
            filename="spec_001_foundation.docx",
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            raw_bytes=_build_docx_bytes(
                heading="Section 3.1 Foundation Concrete Specification",
                paragraphs=(
                    "Exterior foundation footings require minimum compressive strength of 35 MPa.",
                    "Concrete curing duration is minimum 7 days under standard ambient exposure.",
                ),
            ),
            revision_id="rev-A",
            doc_lineage_id="lin-concrete",
            effective_from="2026-01-10",
            effective_until="2026-03-31",
            approval_status="superseded",
        ),
        # 2. Multi-page PDF roof insulation spec (page 2 Section 4.2: 120 mm)
        _MessyDocSpec(
            doc_id="SPEC-072-PDF",
            filename="spec_072_roof_envelope.pdf",
            content_type="application/pdf",
            raw_bytes=_build_multipage_pdf_bytes(
                "Cover Sheet and Document Control Matrix for Envelope Submittals Rev 1.",
                "Section 4.2 Roof thermal insulation thickness is 120 mm for Cold Roof Assembly.",
                "Appendix A Quality Inspection Signoff and Warranty Certificate Template.",
            ),
            revision_id="rev-1",
            doc_lineage_id="lin-envelope",
            effective_from="2026-02-01",
        ),
        # 3. Structural baseline DOCX for roof framing (for partial amendment target & wind uplift)
        _MessyDocSpec(
            doc_id="STR-110",
            filename="str_110_framing.docx",
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            raw_bytes=_build_docx_bytes(
                heading="Section 2.4 Secondary Roof Purlins and Mezzanine",
                paragraphs=(
                    "Section 2.4.1 Mezzanine live load allowance is 4.8 kPa across bays B1 to B6.",
                    "Section 2.4.2 Secondary steel beam deflection limit is 25 mm.",
                ),
            ),
            revision_id="rev-1",
            doc_lineage_id="lin-framing",
            effective_from="2026-01-20",
        ),
        # 4. Fire safety DOCX (interior scoped vs unscoped pair for INDETERMINATE)
        _MessyDocSpec(
            doc_id="FIRE-201",
            filename="fire_201_partitions.docx",
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            raw_bytes=_build_docx_bytes(
                heading="Section 5.1 Fire Damper Testing",
                paragraphs=(
                    "Interior fire damper actuator closure cycle time is 60 s under emergency trip.",
                ),
            ),
            revision_id="rev-1",
            doc_lineage_id="lin-fire-a",
            effective_from="2026-02-05",
        ),
        # 5. CSV chiller schedule (conflict target against XLSX plant schedule)
        _MessyDocSpec(
            doc_id="MEP-SCH-01",
            filename="mep_chiller_schedule.csv",
            content_type="text/csv",
            raw_bytes=(
                b"tag,description,requirement\n"
                b"CH-01,Primary chilled water plant cooling capacity,1800 kW\n"
                b"PUMP-02,Condenser water pump static head rating,240 kPa\n"
            ),
            revision_id="rev-1",
            doc_lineage_id="lin-chiller",
            effective_from="2026-02-10",
        ),
        # 6. Superseding .xlsx change request for SPEC-001 (40 MPa) -> LEGITIMATE_SUPERSESSION
        _MessyDocSpec(
            doc_id="CR-014",
            filename="cr_014_concrete_upgrade.xlsx",
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            raw_bytes=_build_xlsx_bytes(
                sheets={
                    "ChangeSummary": (
                        ("Scope", "Specification", "Effective"),
                        (
                            "Exterior foundation footings",
                            "minimum compressive strength 40 MPa",
                            "2026-04-01",
                        ),
                    ),
                    "Notes": (
                        ("Item", "Detail"),
                        ("Supersedes", "Supersedes SPEC-001 rev-A structural footing class"),
                    ),
                }
            ),
            revision_id="rev-B",
            doc_lineage_id="lin-concrete",
            effective_from="2026-04-01",
            approval_status="approved",
            supersedes_doc_id="SPEC-001",
        ),
        # 7. Active .md memo citing SPEC-001 with 35 MPa -> STALE_REFERENCE_CONFLICT vs CR-014
        _MessyDocSpec(
            doc_id="MEMO-009",
            filename="memo_009_pour_plan.md",
            content_type="text/markdown",
            raw_bytes=(
                b"# Pour Plan Readiness Memo\n\n"
                b"- **Effective From:** 2026-04-15\n\n"
                b"Per SPEC-001, exterior foundation footings minimum compressive strength remains 35 MPa.\n"
            ),
            revision_id="rev-1",
            doc_lineage_id="lin-pour-memo",
            effective_from="2026-04-15",
        ),
        # 8. Active .md conflicting with SPEC-072-PDF (0.10 m vs 120 mm -> GENUINE_CONTRADICTION)
        _MessyDocSpec(
            doc_id="MEP-401",
            filename="mep_401_roof_load.md",
            content_type="text/markdown",
            raw_bytes=(
                b"# Mechanical Load Calculation\n\n"
                b"## Section 3.3 Roof Insulation Assembly\n"
                b"Roof thermal insulation thickness is 0.10 m across the cold roof assembly.\n"
            ),
            revision_id="rev-1",
            doc_lineage_id="lin-mep-roof",
            effective_from="2026-02-15",
        ),
        # 9. Active .xlsx conflicting with MEP-SCH-01 CSV (310 kPa vs 240 kPa -> GENUINE_CONTRADICTION)
        _MessyDocSpec(
            doc_id="ELEC-502",
            filename="elec_502_plant_feeder.xlsx",
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            raw_bytes=_build_xlsx_bytes(
                sheets={
                    "PlantPower": (
                        ("Equipment", "Allocated Rating"),
                        ("Condenser water pump static head rating", "310 kPa"),
                    ),
                }
            ),
            revision_id="rev-1",
            doc_lineage_id="lin-plant-elec",
            effective_from="2026-02-18",
        ),
        # 10. Multi-page PDF conflicting scope asymmetry vs FIRE-201 (INDETERMINATE: unscoped 90 s vs interior 60 s)
        _MessyDocSpec(
            doc_id="FIRE-202-PDF",
            filename="fire_202_commissioning.pdf",
            content_type="application/pdf",
            raw_bytes=_build_multipage_pdf_bytes(
                "Commissioning Scope and Life Safety Checklist Overview.",
                "Fire damper actuator closure cycle time is 90 s during smoke mode verification.",
                "Signoff sheet for AHJ witness inspection.",
            ),
            revision_id="rev-1",
            doc_lineage_id="lin-fire-b",
            effective_from="2026-02-20",
        ),
        # 11. Partial amendment DOCX amending STR-110 clause 2.4.1
        _MessyDocSpec(
            doc_id="AMD-111",
            filename="amd_111_mezzanine.docx",
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            raw_bytes=_build_docx_bytes(
                heading="Section 2.4.1 Mezzanine Live Load Amendment",
                paragraphs=(
                    "Section 2.4.1 Mezzanine live load allowance is 5.5 kPa across bays B1 to B6.",
                ),
            ),
            revision_id="rev-2",
            doc_lineage_id="lin-framing-amend",
            effective_from="2026-03-10",
            amends_doc_id="STR-110",
            amended_clauses=("2.4.1",),
        ),
    ]

    # Docs 12-30: messy multi-format enterprise records & distractors (non-conflicting across distinct topics)
    extra_docs: list[_MessyDocSpec] = [
        _MessyDocSpec(
            doc_id="DOC-12-XLSX",
            filename="acoustics_zones.xlsx",
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            raw_bytes=_build_xlsx_bytes(
                sheets={
                    "Zones": (
                        ("Room", "Criterion"),
                        ("Lecture theater reverberation time", "0.8 s"),
                        ("Broadcast booth noise criterion", "18 dB"),
                    )
                }
            ),
        ),
        _MessyDocSpec(
            doc_id="DOC-13-CSV",
            filename="elevator_dispatch.csv",
            content_type="text/csv",
            raw_bytes=(
                b"bank,metric,target\n"
                b"LowRise,Rated cabin speed,3.5 m/s\n"
                b"HighRise,Rated cabin capacity,1600 kg\n"
            ),
        ),
        _MessyDocSpec(
            doc_id="DOC-14-PDF",
            filename="geotech_borehole_log.pdf",
            content_type="application/pdf",
            raw_bytes=_build_multipage_pdf_bytes(
                "Geotechnical Investigation Cover Memorandum for North Tower.",
                "Borehole BH-4 reached refusal in unweathered granite bedrock at 28 m depth.",
                "Groundwater standpipe stabilized at 11.4 m below grade.",
            ),
        ),
        _MessyDocSpec(
            doc_id="DOC-15-DOCX",
            filename="glazing_curtainwall.docx",
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            raw_bytes=_build_docx_bytes(
                heading="Section 8.4 Curtainwall Air Infiltration",
                paragraphs=(
                    "Triple-glazed unit center-of-glass solar heat gain coefficient is 0.28.",
                    "Anchor bracket cyclic fatigue rating reaches 500000 cycles.",
                ),
            ),
        ),
        _MessyDocSpec(
            doc_id="DOC-16-PDF",
            filename="switchgear_coordination.pdf",
            content_type="application/pdf",
            raw_bytes=_build_multipage_pdf_bytes(
                "Medium Voltage Substation One-Line Revision Notes.",
                "Section 6.1 Main vacuum circuit breaker interrupting capacity is 40 kA symmetrical.",
                "Protective relay trip coordination margin set to 220 ms.",
            ),
        ),
        _MessyDocSpec(
            doc_id="DOC-17-XLSX",
            filename="solar_array_bom.xlsx",
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            raw_bytes=_build_xlsx_bytes(
                sheets={
                    "PVStrings": (
                        ("Subarray", "Parameter"),
                        ("Rooftop bifacial module peak voltage", "1500 V"),
                        ("Inverter cabinet ingress protection", "IP65"),
                    )
                }
            ),
        ),
        _MessyDocSpec(
            doc_id="DOC-18-CSV",
            filename="stormwater_detention.csv",
            content_type="text/csv",
            raw_bytes=(
                b"basin,parameter,value\n"
                b"WestVault,Detention retention volume,420 m3\n"
                b"EastSwale,Orifice plate diameter,150 mm\n"
            ),
        ),
        _MessyDocSpec(
            doc_id="DOC-19-DOCX",
            filename="telemetry_gateway_sla.docx",
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            raw_bytes=_build_docx_bytes(
                heading="Section 9.1 Building Management Telemetry",
                paragraphs=(
                    "Edge telemetry poll interval is 15 s across BACnet/IP trunks.",
                    "Historian cold archive retention period is 10 years.",
                ),
            ),
        ),
        _MessyDocSpec(
            doc_id="DOC-20-XLSX",
            filename="crane_hoist_clearance.xlsx",
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            raw_bytes=_build_xlsx_bytes(
                sheets={
                    "Rigging": (
                        ("Zone", "Allowance"),
                        ("Tower crane jib tail swing clearance", "14 m"),
                    )
                }
            ),
        ),
        _MessyDocSpec(
            doc_id="DOC-21-CSV",
            filename="lab_fume_hood_airflow.csv",
            content_type="text/csv",
            raw_bytes=(b"hood,setting,spec\nChem-A,Minimum sash face velocity,0.5 m/s\n"),
        ),
        _MessyDocSpec(
            doc_id="DOC-22-CSV",
            filename="acoustic_hangers.csv",
            content_type="text/csv",
            raw_bytes=(
                b"mount,static_deflection,note\n"
                b"SpringIsolator-C,Neoprene pad static compression,22 mm\n"
            ),
        ),
    ]
    docs.extend(extra_docs)

    # 8 additional noisy .md operational notes / meeting minutes (docs 23-30 -> 30 total)
    md_notes = [
        (
            "DOC-23-MD",
            "logistics_gate_schedule.md",
            "# Site Logistics\nNorth gate delivery window opens 06:00 and closes 17:30 daily.\n",
        ),
        (
            "DOC-24-MD",
            "welding_ndt_note.md",
            "# Welding NDT Protocol\nUltrasonic phased-array inspection covers 100 percent of moment splices.\n",
        ),
        (
            "DOC-25-MD",
            "coating_humidity.md",
            "# Protective Coating Memo\nIntumescent primer application requires relative humidity below 80 percent.\n",
        ),
        (
            "DOC-26-MD",
            "lighting_daylight.md",
            "# Daylight Harvesting Note\nPerimeter dimming photosensor setpoint calibrates to 450 lux at desk height.\n",
        ),
        (
            "DOC-27-MD",
            "bim_coordinate_crs.md",
            "# BIM Coordinate Reference\nProject federation grid origin aligns with EPSG:3857 easting tolerance 2 mm.\n",
        ),
        (
            "DOC-28-MD",
            "commissioning_air_balance.md",
            "# TAB Protocol\nDuct leakage test pressure class reaches 750 Pa prior to insulation wrap.\n",
        ),
        (
            "DOC-29-MD",
            "vibration_baseline.md",
            "# Footfall Vibration\nLong-span steel bay peak acceleration remains below 0.05 m/s2 under brisk walk.\n",
        ),
        (
            "DOC-30-MD",
            "backup_generator_fuel.md",
            "# Standby Diesel Tank\nSub-base double-wall day tank stores 18000 L UL-142 diesel fuel.\n",
        ),
    ]
    for doc_id, fname, body in md_notes:
        docs.append(
            _MessyDocSpec(
                doc_id=doc_id,
                filename=fname,
                content_type="text/markdown",
                raw_bytes=body.encode("utf-8"),
            )
        )

    assert len(docs) == 30, f"Expected 30 messy docs, got {len(docs)}"
    return docs


@dataclass(frozen=True)
class _MessyQuerySpec:
    query_id: str
    query: str
    mode: NavigatorTaskMode
    expect_abstained: bool = False
    as_of_date: str | None = None
    include_superseded: bool = True
    tolerance_policy: AcceptanceTolerancePolicy | None = None
    expected_answer_terms: tuple[str, ...] = ()
    expected_doc_ids: tuple[str, ...] = ()
    expected_page_by_doc: tuple[tuple[str, int], ...] = ()
    expected_clause_by_doc: tuple[tuple[str, str], ...] = ()
    expected_conflict_class: ConflictClassification | None = None
    expected_conflict_docs: tuple[str, str] | None = None


def _messy_queries() -> tuple[_MessyQuerySpec, ...]:
    return (
        # 1. Multi-page PDF localization: exact page 2 + clause 4.2
        _MessyQuerySpec(
            query_id="MQ01_PDF_PAGE2",
            query="What is roof thermal insulation thickness in SPEC-072-PDF?",
            mode=NavigatorTaskMode.LOCAL,
            expected_answer_terms=("120", "mm"),
            expected_doc_ids=("SPEC-072-PDF",),
            expected_page_by_doc=(("SPEC-072-PDF", 2),),
            expected_clause_by_doc=(("SPEC-072-PDF", "4.2"),),
        ),
        # 2. Current approved XLSX supersession lookup
        _MessyQuerySpec(
            query_id="MQ02_XLSX_ACTIVE",
            query="What is the approved exterior foundation footings compressive strength in CR-014?",
            mode=NavigatorTaskMode.LOCAL,
            include_superseded=False,
            expected_answer_terms=("40", "mpa"),
            expected_doc_ids=("CR-014",),
        ),
        # 3. Historical as_of_date query recovering superseded SPEC-001 (35 MPa)
        _MessyQuerySpec(
            query_id="MQ03_TEMPORAL_AS_OF",
            query="What was exterior foundation footings minimum compressive strength on 2026-02-01?",
            mode=NavigatorTaskMode.LOCAL,
            as_of_date="2026-02-01",
            expected_answer_terms=("35", "mpa"),
            expected_doc_ids=("SPEC-001",),
        ),
        # 4. Cross-format GENUINE_CONTRADICTION (.pdf 120 mm vs .md 0.10 m)
        _MessyQuerySpec(
            query_id="MQ04_CONFLICT_PDF_MD",
            query="Audit roof thermal insulation thickness conflicts",
            mode=NavigatorTaskMode.GLOBAL_AUDIT,
            expected_answer_terms=("120", "0.10"),
            expected_doc_ids=("SPEC-072-PDF", "MEP-401"),
            expected_conflict_class=ConflictClassification.GENUINE_CONTRADICTION,
            expected_conflict_docs=("MEP-401", "SPEC-072-PDF"),
        ),
        # 5. Cross-format GENUINE_CONTRADICTION (.csv 240 kPa vs .xlsx 310 kPa)
        _MessyQuerySpec(
            query_id="MQ05_CONFLICT_CSV_XLSX",
            query="Audit condenser water pump static head rating conflicts",
            mode=NavigatorTaskMode.GLOBAL_AUDIT,
            expected_answer_terms=("240", "310"),
            expected_doc_ids=("MEP-SCH-01", "ELEC-502"),
            expected_conflict_class=ConflictClassification.GENUINE_CONTRADICTION,
            expected_conflict_docs=("ELEC-502", "MEP-SCH-01"),
        ),
        # 6. Cross-format LEGITIMATE_SUPERSESSION (.docx 35 MPa -> .xlsx 40 MPa)
        _MessyQuerySpec(
            query_id="MQ06_SUPERSESSION_DOCX_XLSX",
            query="Audit exterior foundation footings concrete compressive strength",
            mode=NavigatorTaskMode.GLOBAL_AUDIT,
            expected_answer_terms=("40", "35"),
            expected_doc_ids=("SPEC-001", "CR-014"),
            expected_conflict_class=ConflictClassification.LEGITIMATE_SUPERSESSION,
            expected_conflict_docs=("CR-014", "SPEC-001"),
        ),
        # 7. STALE_REFERENCE_CONFLICT (.md memo citing superseded SPEC-001 vs CR-014 .xlsx)
        _MessyQuerySpec(
            query_id="MQ07_STALE_REF_MD_XLSX",
            query="Audit exterior foundation footings concrete compressive strength",
            mode=NavigatorTaskMode.GLOBAL_AUDIT,
            expected_answer_terms=("35", "40"),
            expected_doc_ids=("MEMO-009", "CR-014"),
            expected_conflict_class=ConflictClassification.STALE_REFERENCE_CONFLICT,
            expected_conflict_docs=("CR-014", "MEMO-009"),
        ),
        # 8. INDETERMINATE scope asymmetry (interior .docx 60 s vs unscoped .pdf 90 s)
        _MessyQuerySpec(
            query_id="MQ08_INDETERMINATE_SCOPE",
            query="Audit fire damper actuator closure cycle time",
            mode=NavigatorTaskMode.GLOBAL_AUDIT,
            expected_answer_terms=("60", "90"),
            expected_doc_ids=("FIRE-201", "FIRE-202-PDF"),
            expected_conflict_class=ConflictClassification.INDETERMINATE,
            expected_conflict_docs=("FIRE-201", "FIRE-202-PDF"),
        ),
        # 9-12. Four off-topic / unanswerable queries verifying fail-closed abstention
        _MessyQuerySpec(
            query_id="MQ09_ABSTAIN_ASTRO",
            query="What is Jupiter orbital eccentricity measured by Voyager?",
            mode=NavigatorTaskMode.LOCAL,
            expect_abstained=True,
        ),
        _MessyQuerySpec(
            query_id="MQ10_ABSTAIN_TAX",
            query="What was the 1994 municipal stamp duty rebate percentage?",
            mode=NavigatorTaskMode.LOCAL,
            expect_abstained=True,
        ),
        _MessyQuerySpec(
            query_id="MQ11_ABSTAIN_BIO",
            query="Describe mitochondrial haplotype mutation genetics in emperor penguins",
            mode=NavigatorTaskMode.LOCAL,
            expect_abstained=True,
        ),
        _MessyQuerySpec(
            query_id="MQ12_ABSTAIN_MARITIME",
            query="Determine Mariana Trench abyssal basalt mineral taxonomy",
            mode=NavigatorTaskMode.LOCAL,
            expect_abstained=True,
        ),
    )


async def _evaluate_messy_suite_async() -> dict[str, Any]:
    docs = _build_30_messy_documents()
    queries = _messy_queries()
    format_counts: Counter[str] = Counter()

    with tempfile.TemporaryDirectory(prefix="hbllm_messy_v2_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        service = LargeIOService(db_path=tmp_path / "messy_benchmark.db", rehydrate_on_boot=True)
        try:
            service.register_collection(
                tenant_id="bench_messy_t1",
                project_id="proj_messy",
                collection_id="messy_v2",
                name="Messy Multi-Format Enterprise Benchmark v2",
            )
            t_ingest0 = time.perf_counter()
            for idx, spec in enumerate(docs):
                extracted = extract_bytes_document(
                    spec.raw_bytes,
                    filename=spec.filename,
                    content_type=spec.content_type,
                )
                format_counts[extracted.format] += 1
                service.ingest_collection_document(
                    tenant_id="bench_messy_t1",
                    project_id="proj_messy",
                    collection_id="messy_v2",
                    doc_id=spec.doc_id,
                    content=extracted.markdown_text,
                    revision_id=spec.revision_id,
                    doc_lineage_id=spec.doc_lineage_id or spec.doc_id,
                    effective_from=spec.effective_from,
                    effective_until=spec.effective_until,
                    approval_status=spec.approval_status,
                    supersedes_doc_id=spec.supersedes_doc_id,
                    amends_doc_id=spec.amends_doc_id,
                    amended_clauses=spec.amended_clauses,
                    doc_metadata={
                        **extracted.metadata,
                        "source_format": extracted.format,
                        "source_filename": spec.filename,
                    },
                    rebuild_collection_graph=(idx == len(docs) - 1),
                )
            ingest_total_ms = (time.perf_counter() - t_ingest0) * 1000.0

            answer_recalls: list[float] = []
            evidence_recalls: list[float] = []
            conflict_hits: list[float] = []
            abstention_hits: list[float] = []
            page_attr_hits: list[float] = []
            latencies: list[float] = []
            total_llm_tokens = 0
            per_query: list[dict[str, Any]] = []

            for qspec in queries:
                t0 = time.perf_counter()
                res = await service.query_collection(
                    tenant_id="bench_messy_t1",
                    project_id="proj_messy",
                    collection_id="messy_v2",
                    query=qspec.query,
                    mode=qspec.mode,
                    as_of_date=qspec.as_of_date,
                    include_superseded=qspec.include_superseded,
                    tolerance_policy=qspec.tolerance_policy,
                    use_transducer=False,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(elapsed_ms)
                total_llm_tokens += int(res.get("metrics", {}).get("llm_tokens_used", 0))

                if qspec.expect_abstained:
                    ok_abstain = bool(res.get("abstained")) and len(res.get("evidence", ())) == 0
                    abstention_hits.append(1.0 if ok_abstain else 0.0)
                    per_query.append(
                        {
                            "query_id": qspec.query_id,
                            "abstained": res.get("abstained"),
                            "passed": ok_abstain,
                            "latency_ms": round(elapsed_ms, 3),
                        }
                    )
                    continue

                if res.get("abstained"):
                    abstention_ok = False
                else:
                    abstention_ok = True

                ans_blob = (
                    str(res.get("answer", ""))
                    + " "
                    + " ".join(str(it.get("excerpt", "")) for it in res.get("evidence", ()))
                ).lower()
                if qspec.expected_answer_terms:
                    term_hits = sum(1 for t in qspec.expected_answer_terms if t.lower() in ans_blob)
                    ans_rec = term_hits / len(qspec.expected_answer_terms)
                else:
                    ans_rec = 1.0
                answer_recalls.append(ans_rec)

                returned_docs = {str(it.get("doc_id", "")) for it in res.get("evidence", ())}
                if qspec.expected_doc_ids:
                    ev_hits = sum(1 for d in qspec.expected_doc_ids if d in returned_docs)
                    ev_rec = ev_hits / len(qspec.expected_doc_ids)
                else:
                    ev_rec = 1.0
                evidence_recalls.append(ev_rec)

                conflict_ok: float | None = None
                if (
                    qspec.expected_conflict_class is not None
                    and qspec.expected_conflict_docs is not None
                ):
                    target_pair = tuple(sorted(qspec.expected_conflict_docs))
                    matched = any(
                        str(cf.get("conflict_class", "")).lower()
                        == qspec.expected_conflict_class.value
                        and tuple(sorted((str(cf.get("doc_a", "")), str(cf.get("doc_b", "")))))
                        == target_pair
                        for cf in res.get("conflicts", ())
                    )
                    conflict_ok = 1.0 if matched else 0.0
                    conflict_hits.append(conflict_ok)

                for doc_id_exp, page_exp in qspec.expected_page_by_doc:
                    matched_items = [
                        it for it in res.get("evidence", ()) if str(it.get("doc_id")) == doc_id_exp
                    ]
                    ok_page = any(it.get("page_number") == page_exp for it in matched_items)
                    page_attr_hits.append(1.0 if ok_page else 0.0)

                for doc_id_exp, clause_exp in qspec.expected_clause_by_doc:
                    matched_items = [
                        it for it in res.get("evidence", ()) if str(it.get("doc_id")) == doc_id_exp
                    ]
                    ok_clause = any(it.get("clause_ref") == clause_exp for it in matched_items)
                    page_attr_hits.append(1.0 if ok_clause else 0.0)

                per_query.append(
                    {
                        "query_id": qspec.query_id,
                        "abstained": res.get("abstained"),
                        "not_falsely_abstained": abstention_ok,
                        "answer_recall": round(ans_rec, 4),
                        "evidence_recall": round(ev_rec, 4),
                        "conflict_match": conflict_ok,
                        "latency_ms": round(elapsed_ms, 3),
                    }
                )

            sorted_lat = sorted(latencies)
            p95_idx = min(len(sorted_lat) - 1, max(0, int(round(0.95 * (len(sorted_lat) - 1)))))
            return {
                "suite_name": "messy_enterprise_v2",
                "doc_count": len(docs),
                "format_counts": dict(sorted(format_counts.items())),
                "query_count": len(queries),
                "answerable_queries": len(answer_recalls),
                "unanswerable_queries": len(abstention_hits),
                "answer_recall": round(statistics.mean(answer_recalls), 4),
                "evidence_recall": round(statistics.mean(evidence_recalls), 4),
                "conflict_accuracy": round(statistics.mean(conflict_hits), 4)
                if conflict_hits
                else 1.0,
                "abstention_accuracy": round(statistics.mean(abstention_hits), 4)
                if abstention_hits
                else 1.0,
                "page_attribution_accuracy": round(statistics.mean(page_attr_hits), 4)
                if page_attr_hits
                else 1.0,
                "mean_latency_ms": round(statistics.mean(latencies), 3),
                "p95_latency_ms": round(sorted_lat[p95_idx], 3),
                "ingest_total_ms": round(ingest_total_ms, 3),
                "llm_tokens_used": total_llm_tokens,
                "per_query": per_query,
            }
        finally:
            service.close()


def run_messy_enterprise_benchmark() -> dict[str, Any]:
    """Run the 30-doc, 12-query messy multi-format benchmark v2 hermetically."""
    return asyncio.run(_evaluate_messy_suite_async())
