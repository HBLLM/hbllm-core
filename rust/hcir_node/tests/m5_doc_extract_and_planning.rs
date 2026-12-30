//! M5 closure integration tests:
//! - Pure-Rust bounded document extraction for FlateDecode PDF, `.docx`, `.xlsx`, `.epub`.
//! - Negative security fixtures: zip bomb / compression ratio limit, path traversal, encrypted
//!   ZIP, corrupt CRC32, encrypted PDF, corrupt FlateDecode stream, malformed header.
//! - Node capability execution of STRIPS delete-effects (`planner_mode: "strips"`) and SSP
//!   Bellman risk-backup planning (`planning.solve_ssp`), keeping additive default intact.

use std::io::Write;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::write::{DeflateEncoder, ZlibEncoder};
use flate2::Compression;
use hbllm_hcir_vm::{BranchMode, CognitiveMode, CognitiveStatus};
use hbllm_node::doc_extract::{extract_document_bytes, DocExtractError};
use hbllm_node::{AtomicDocumentStore, AuthClaims, AuthService, NodeServerState, SessionKey};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn build_zip(entries: &[(&str, &[u8], u16, u16, bool)]) -> Vec<u8> {
    // (name, data, method[0|8], flags, corrupt_crc)
    let mut buf = Vec::new();
    let mut cd = Vec::new();
    for &(name, data, method, flags, corrupt_crc) in entries {
        let local_off = buf.len() as u32;
        let payload = if method == 8 {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
            enc.write_all(data).unwrap();
            enc.finish().unwrap()
        } else {
            data.to_vec()
        };
        let mut c = crc32(data);
        if corrupt_crc {
            c ^= 0xDEAD_BEEF;
        }
        let nb = name.as_bytes();
        // Local header
        buf.extend_from_slice(b"PK\x03\x04");
        buf.extend_from_slice(&20u16.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&method.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&c.to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(nb);
        buf.extend_from_slice(&payload);
        // Central directory header
        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&flags.to_le_bytes());
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&c.to_le_bytes());
        cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&local_off.to_le_bytes());
        cd.extend_from_slice(nb);
    }
    let cd_off = buf.len() as u32;
    let cd_len = cd.len() as u32;
    buf.extend_from_slice(&cd);
    buf.extend_from_slice(b"PK\x05\x06");
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    buf.extend_from_slice(&cd_len.to_le_bytes());
    buf.extend_from_slice(&cd_off.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf
}

#[test]
fn m5_doc_extract_flatedecode_pdf_docx_xlsx_epub_and_security_negatives() {
    // 1. FlateDecode compressed PDF stream succeeds.
    let mut zenc = ZlibEncoder::new(Vec::new(), Compression::default());
    zenc.write_all(b"BT (Compressed PDF Hello) Tj ET").unwrap();
    let compressed = zenc.finish().unwrap();
    let mut pdf =
        b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj\n2 0 obj << /Filter /FlateDecode >>\nstream\n"
            .to_vec();
    pdf.extend_from_slice(&compressed);
    pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF");
    let doc = extract_document_bytes("d_pdf", &pdf, "spec.pdf", "application/pdf").unwrap();
    assert!(doc.markdown_text.contains("Compressed PDF Hello"));

    // Encrypted & corrupt PDFs rejected fail-closed.
    let enc_pdf = b"%PDF-1.4\n/Encrypt << /V 2 >>\n%%EOF";
    assert!(matches!(
        extract_document_bytes("d_epdf", enc_pdf, "enc.pdf", "application/pdf"),
        Err(DocExtractError::UnavailableProvider(_))
    ));
    let bad_pdf = b"%PDF-1.4\n<< /Filter /FlateDecode >>\nstream\nnot_zlib\nendstream\n%%EOF";
    assert!(matches!(
        extract_document_bytes("d_bpdf", bad_pdf, "bad.pdf", "application/pdf"),
        Err(DocExtractError::InvalidInput(_))
    ));

    // 2. Valid DOCX with heading & paragraph (deflate-compressed).
    let docx_xml = br#"<w:document><w:body><w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Safety Manual</w:t></w:r></w:p><w:p><w:r><w:t>Inspect valve &amp; gauge.</w:t></w:r></w:p></w:body></w:document>"#;
    let docx = build_zip(&[("word/document.xml", docx_xml, 8, 0, false)]);
    let d_docx = extract_document_bytes("d_docx", &docx, "manual.docx", "").unwrap();
    assert_eq!(d_docx.headings[0].text, "Safety Manual");
    assert!(d_docx.markdown_text.contains("Inspect valve & gauge."));

    // 3. Valid XLSX with shared strings + inline numeric cell.
    let shared_xml =
        br#"<sst><si><t>Device</t></si><si><t>MaxBar</t></si><si><t>PumpA</t></si></sst>"#;
    let sheet_xml = br#"<worksheet><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>5</v></c></row></sheetData></worksheet>"#;
    let xlsx = build_zip(&[
        ("xl/sharedStrings.xml", shared_xml, 8, 0, false),
        ("xl/worksheets/sheet1.xml", sheet_xml, 8, 0, false),
    ]);
    let d_xlsx = extract_document_bytes("d_xlsx", &xlsx, "specs.xlsx", "").unwrap();
    assert!(d_xlsx.markdown_text.contains("| Device | MaxBar |"));
    assert!(d_xlsx.markdown_text.contains("| PumpA | 5 |"));

    // 4. Valid EPUB respecting OPF spine order.
    let opf = br#"<package><manifest><item id="c1" href="ch1.xhtml"/><item id="c2" href="ch2.xhtml"/></manifest><spine><itemref idref="c2"/><itemref idref="c1"/></spine></package>"#;
    let ch1 = br#"<html><body><h1>SecondInSpine</h1></body></html>"#;
    let ch2 = br#"<html><body><h1>FirstInSpine</h1></body></html>"#;
    let epub = build_zip(&[
        ("OEBPS/content.opf", opf, 0, 0, false),
        ("OEBPS/ch1.xhtml", ch1, 8, 0, false),
        ("OEBPS/ch2.xhtml", ch2, 8, 0, false),
    ]);
    let d_epub = extract_document_bytes("d_epub", &epub, "book.epub", "").unwrap();
    assert!(
        d_epub.markdown_text.find("FirstInSpine").unwrap()
            < d_epub.markdown_text.find("SecondInSpine").unwrap()
    );

    // 5. Security negatives: path traversal, encrypted flag, corrupt CRC, compression-ratio bomb.
    let trav = build_zip(&[("../evil.xml", b"<x/>", 0, 0, false)]);
    assert!(matches!(
        extract_document_bytes("d_t", &trav, "bad.docx", ""),
        Err(DocExtractError::InvalidInput(_))
    ));
    let enc = build_zip(&[("word/document.xml", docx_xml, 8, 1, false)]);
    assert!(matches!(
        extract_document_bytes("d_e", &enc, "enc.docx", ""),
        Err(DocExtractError::UnavailableProvider(_))
    ));
    let crc_bad = build_zip(&[("word/document.xml", docx_xml, 8, 0, true)]);
    assert!(matches!(
        extract_document_bytes("d_c", &crc_bad, "crc.docx", ""),
        Err(DocExtractError::InvalidInput(_))
    ));
    let bomb_raw = vec![b'A'; 200_000];
    let bomb_zip = build_zip(&[("word/document.xml", &bomb_raw, 8, 0, false)]);
    assert!(matches!(
        extract_document_bytes("d_b", &bomb_zip, "bomb.docx", ""),
        Err(DocExtractError::InvalidInput(_))
    ));
}

#[test]
fn m5_node_capability_port_strips_and_ssp_modes() {
    let dir =
        std::env::temp_dir().join(format!("hbllm_m5_plan_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let auth = AuthService::new("m5-secret-0123456789abcdef");
    let now = now_ms();
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-m5".into(),
            key: SessionKey {
                tenant_id: "t_m5".into(),
                workspace_id: "w_m5".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: ["kb.read", "planning.read"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            expires_at_ms: now + 180_000,
            issued_epoch: 0,
        })
        .unwrap();
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let grant = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok, now)
        .unwrap();

    // STRIPS mode handles delete_effects cleanly via opt-in `planner_mode: "strips"`.
    let strips = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({
            "planner_mode": "strips",
            "satisfied_facts": ["locked"],
            "goal": ["unlocked"],
            "operators": [
                {"id": "op_unlock", "capability": "unlock", "preconditions": ["locked"], "effects": ["unlocked", "!locked"], "cost": 2}
            ]
        }),
    );
    assert_eq!(strips.status, CognitiveStatus::ProposalOnly, "{strips:?}");
    assert_eq!(strips.payload["planner_mode"], "strips");
    assert_eq!(strips.payload["order"], serde_json::json!(["op_unlock"]));
    assert_eq!(strips.payload["total_cost"], 2);
    assert_eq!(strips.payload["simulated_verified"], true);

    // SSP Bellman mode solves detour around lethal hazard cell via existing `planning.generate_candidates`.
    let ssp = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({
            "planner_mode": "ssp",
            "height": 3,
            "width": 3,
            "start": [0, 0],
            "target_cells": [[0, 2]],
            "obstacles": [false, false, false, false, false, false, false, false, false],
            "lethal_costs": [0.0, 500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "action_kernels": [
                [[0, 1, 1.0]],
                [[0, -1, 1.0]],
                [[1, 0, 1.0]],
                [[-1, 0, 1.0]]
            ],
            "first_blocked": [false, false, false, false]
        }),
    );
    assert_eq!(ssp.status, CognitiveStatus::ProposalOnly, "{ssp:?}");
    assert_eq!(ssp.payload["planner_mode"], "ssp");
    assert_eq!(
        ssp.payload["action_indices"],
        serde_json::json!([2, 0, 0, 3])
    );

    let _ = std::fs::remove_dir_all(&dir);
}
