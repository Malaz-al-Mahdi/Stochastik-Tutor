import pymupdf

from stochastik_tutor.retrieval.ingest import load_markdown_chunks
from stochastik_tutor.retrieval.pdf_import import clean_text, convert_folder, extract_slides


def test_clean_text_repairs_beamer_artefacts():
    raw = "Unabh¨angige Ereignisse ▶ Stoﬀ der Vorlesung, Mail: kurt@math.uni-frankfurt.de"
    assert clean_text(raw) == "Unabhängige Ereignisse - Stoff der Vorlesung, Mail: [E-Mail]"


def make_pdf(path, pages):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(path)


def test_slides_use_footer_number_and_merge_overlays(tmp_path):
    pdf = tmp_path / "VL3.pdf"
    make_pdf(pdf, [
        "Bedingte Wahrscheinlichkeit: Definition und erste Beispiele\n1 / 2",
        "Bayes-Formel: P(B|A) berechnen\n2 / 2",
        "Bayes-Formel: P(B|A) berechnen, mit Gesamtwahrscheinlichkeit im Nenner\n2 / 2",
    ])
    slides = extract_slides(pdf)
    assert [number for number, _ in slides] == [1, 2]
    assert "Nenner" in slides[1][1]


def test_convert_folder_writes_loadable_chunks(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    make_pdf(raw / "VL24 (1).pdf", ["Testen von Hypothesen: Nullhypothese und Alternative\n1 / 1"])
    convert_folder(raw, out)
    chunks = load_markdown_chunks(out / "vl24.md")
    assert chunks[0].citation == "Vorlesung 24, Folie 1"
