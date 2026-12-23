"""Use real PDF text/image geometry with a deterministic recognizer."""
import json

import pymupdf
import pytest

from evidence_rag import pdf_extract
from evidence_rag.ocr import OCRPage


def document():
    with pymupdf.open() as pdf:
        image = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 120, 24))
        image.clear_with(200)
        for has_text, has_image in [(True, False), (False, True), (True, True)]:
            page = pdf.new_page(width=300, height=240)
            if has_text:
                page.insert_text((50, 111), 'Amount 100')
            if has_image:
                page.insert_image((10, 10, 130, 34), pixmap=image)
        return pdf.tobytes()


def fake_ocr(page):
    return OCRPage(page.number+1, 'Header\nAmount 100\n7', (.98, .99, .99),
                   ((20, 20, 260, 68), (100, 200, 220, 200, 220, 224, 100, 224),
                    (280, 425, 300, 449)), 600, 480)


@pytest.mark.parametrize('mode,attempted', [
    ('native', []), ('fallback', [2]), ('auto', [2, 3]), ('dual', [1, 2, 3]),
])
def test_mode_calls_and_mixed_header_footer(monkeypatch, mode, attempted):
    calls = []
    def recognize(page):
        calls.append(page.number+1)
        return fake_ocr(page)
    monkeypatch.setattr(pdf_extract, '_recognize', recognize)
    pages, report = pdf_extract.extract_pdf(document(), mode)
    assert calls == report['ocr_pages'] == attempted
    assert len(pages) == report['page_count'] == 3
    assert report['review'] == report['warnings'] == []
    assert json.loads(json.dumps(report)) == report
    assert pages[1] == ('Header\nAmount 100\n7' if attempted else '')
    assert pages[2].splitlines() == (['Header', 'Amount 100', '7'] if 3 in attempted else ['Amount 100'])
    assert report['pages'][2]['added_lines'] == (2 if 3 in attempted else 0)


def test_conflict_keeps_native_and_two_readings(monkeypatch):
    def recognize(page):
        return OCRPage(1, 'Amount 10', (.999,), ((50, 101, 110, 113),), 300, 240)
    monkeypatch.setattr(pdf_extract, '_recognize', recognize)
    pages, report = pdf_extract.extract_pdf(document())
    assert pages[2] == 'Amount 100\n'
    assert report['review'] == [dict(page=3, native_text='Amount 100',
                                    ocr_text='Amount 10', reason='text_conflict')]


@pytest.mark.parametrize('failure,reason', [
    (ImportError, 'ocr_unavailable'), (RuntimeError, 'ocr_failed'),
])
def test_ocr_failure_preserves_pages_and_does_not_expose_error(monkeypatch, failure, reason):
    def failed(page):
        raise failure('private-path')
    monkeypatch.setattr(pdf_extract, '_recognize', failed)
    pages, report = pdf_extract.extract_pdf(document())
    assert pages == ['Amount 100\n', '', 'Amount 100\n']
    assert [(r['page'],r['reason']) for r in report['warnings']] == [(2,reason), (3,reason)]
    assert 'private-path' not in json.dumps(report)


def test_rotated_page_compares_in_render_coordinates(monkeypatch):
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=240)
        page.insert_text((50,111), 'Amount 100')
        page.set_rotation(90)
        raw = doc.tobytes()
    monkeypatch.setattr(pdf_extract, '_recognize', lambda p: OCRPage(
        1, 'Amount 100', (.99,), ((126, 50, 142, 115),), 240, 300))
    pages, report = pdf_extract.extract_pdf(raw, 'dual')
    assert pages == ['Amount 100\n']
    assert report['review'] == []


def test_no_ocr_output_and_unlocated_mixed_lines(monkeypatch):
    def recognize(page):
        return OCRPage(page.number+1, 'New' if page.number==2 else '', (), (), 300, 240)
    monkeypatch.setattr(pdf_extract, '_recognize', recognize)
    pages, report = pdf_extract.extract_pdf(document())
    assert report['warnings'] == [dict(page=2, reason='ocr_no_text')]
    assert report['review'][0]['reason'] == 'missing_ocr_position'
    assert pages[2] == 'Amount 100\n'


def test_broken_native_text_goes_to_ocr(monkeypatch):
    original = pymupdf.Page.get_textpage
    def broken(page, *args, **kwargs):
        if page.number == 0:
            raise RuntimeError('damaged text layer')
        return original(page, *args, **kwargs)
    monkeypatch.setattr(pymupdf.Page, 'get_textpage', broken)
    monkeypatch.setattr(pdf_extract, '_recognize', fake_ocr)
    pages, report = pdf_extract.extract_pdf(document())
    assert report['pages'][0]['source'] == 'ocr'
    assert report['warnings'][0]['reason'] == 'native_failed'
    assert pages[0] == 'Header\nAmount 100\n7'
