"""Unit tests for structured textbook preprocessing, coreference, and HTML extraction."""

from __future__ import annotations

from hbllm.hcir.capabilities.web_capabilities import SimpleHTMLTextExtractor
from hbllm.hcir.language.discourse_structure import (
    clean_markdown_inline,
    expand_sentence_structures,
    preprocess_structured_document,
)
from hbllm.hcir.language.reading_curriculum import extract_propositions_from_text


def _triples(text: str) -> set[tuple[str, str, str]]:
    return {
        (p.subject, p.relation, p.obj)
        for p in extract_propositions_from_text(text, include_extended=True)
    }


def test_clean_markdown_inline_strips_links_citations_and_emphasis() -> None:
    raw = "A [capacitor](https://example.com/cap)[1][2, 3] stores `electric_charge` **energy**.[citation needed]"
    cleaned = clean_markdown_inline(raw)
    assert cleaned == "A capacitor stores electric_charge energy."


def test_markdown_table_extracts_taxonomic_and_meronymic_facts() -> None:
    md = """
# Biology Table

| Organelle | Type | Function | Components |
| --- | --- | --- | --- |
| Mitochondrion | Eukaryotic organelle | Cellular respiration | Cristae |
| Chloroplast | Plastid | Photosynthesis | Thylakoids |
"""
    triples = _triples(md)
    assert ("mitochondrion", "is_a", "organelle") in triples or (
        "mitochondrion",
        "is_a",
        "eukaryotic_organelle",
    ) in triples
    assert ("mitochondrion", "enables", "respiration") in triples or (
        "mitochondrion",
        "enables",
        "cellular_respiration",
    ) in triples
    assert ("mitochondrion", "contain", "cristae") in triples
    assert ("chloroplast", "is_a", "plastid") in triples
    assert ("chloroplast", "enables", "photosynthesis") in triples


def test_topic_lead_in_taxonomic_and_meronymic_lists() -> None:
    md = """
Types of rock:
- Basalt
- Granite

A plant_cell consists of:
- Cell_wall
- Vacuole
"""
    triples = _triples(md)
    assert ("basalt", "is_a", "rock") in triples
    assert ("granite", "is_a", "rock") in triples
    assert ("plant_cell", "contain", "cell_wall") in triples
    assert ("plant_cell", "contain", "vacuole") in triples


def test_glossary_followed_by_pronoun_demonstrative_and_possessive() -> None:
    md = """
# Photosynthesis

**Chloroplast**: is a plastid. It converts sunlight into glucose.

This organelle contains chlorophyll. Its stroma enables carbon_fixation.
"""
    triples = _triples(md)
    assert ("chloroplast", "is_a", "plastid") in triples
    assert any(s == "chloroplast" and r == "convert" for s, r, _ in triples)
    assert ("chloroplast", "contain", "chlorophyll") in triples
    assert any(
        s.startswith("chloroplast") and r == "enables" and o == "carbon_fixation"
        for s, r, o in triples
    )


def test_appositive_and_dash_definition_expansion() -> None:
    assert expand_sentence_structures("Mitosis, a cell division, produces two nuclei.") == [
        "Mitosis is a cell division.",
        "Mitosis produces two nuclei.",
    ]
    assert expand_sentence_structures("ATP (also known as nucleotide) powers transport.") == [
        "ATP is a nucleotide.",
        "ATP powers transport.",
    ]

    md = "Photosynthesis, a biochemical process, requires sunlight."
    triples = _triples(md)
    assert ("photosynthesis", "is_a", "process") in triples or (
        "photosynthesis",
        "is_a",
        "biochemical_process",
    ) in triples
    assert ("photosynthesis", "requires", "sunlight") in triples


def test_preprocess_structured_document_tracks_section_topics() -> None:
    md = """
## Chapter 3: Electromagnetism

It produces magnetic_flux.
"""
    blocks = preprocess_structured_document(md)
    assert len(blocks) == 1
    assert blocks[0].section_topic == "Electromagnetism"
    triples = _triples(md)
    assert ("electromagnetism", "produce", "magnetic_flux") in triples


def test_simple_html_extractor_removes_boilerplate_and_keeps_article_structure() -> None:
    noisy_html = """
    <html>
      <head><title>Cell Biology</title><script>var bad = 1;</script></head>
      <body>
        <div class="cookie-banner">Accept all cookies now to continue browsing.</div>
        <div id="sidebar">Trending links: Buy textbooks now!</div>
        <article>
          <h1>Mitochondrion</h1>
          <p>A mitochondrion is a membrane-bound organelle that generates chemical energy.</p>
          <ul>
            <li>**Cristae**: is an inner fold.</li>
          </ul>
          <table>
            <tr><th>Molecule</th><th>Function</th></tr>
            <tr><td>ATP</td><td>Cellular energy</td></tr>
          </table>
        </article>
        <div class="comments">User123: Great article subscribe to newsletter!</div>
      </body>
    </html>
    """
    ext = SimpleHTMLTextExtractor()
    ext.feed(noisy_html)
    title, md = ext.get_result()
    assert title == "Cell Biology"
    assert "Accept all cookies" not in md
    assert "Buy textbooks" not in md
    assert "subscribe to newsletter" not in md
    assert "# Mitochondrion" in md
    assert "| ATP | Cellular energy |" in md
