"""PDF parsing, receipts, and reading order at the actual HTTP and CLI boundaries."""
import json
import sys

import pymupdf
import pytest
from fastapi.testclient import TestClient

from evidence_rag import cli, pdf_extract
from evidence_rag.api import app
from evidence_rag.catalog import Catalog
from evidence_rag.ocr import OCRPage


def source(path, text=''):
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=240)
        if text:
            page.insert_text((50, 110), text, fontname='china-s')
        doc.save(path)


@pytest.fixture
def admin(tmp_path, monkeypatch):
    monkeypatch.setenv('EVIDENCE_RAG_DB', str(tmp_path/'db'))
    monkeypatch.setenv('EVIDENCE_RAG_INGEST_DIR', str(tmp_path))
    monkeypatch.setenv('EVIDENCE_RAG_AUTH', '{"a":"admin","b":"reader"}')
    monkeypatch.setenv('EVIDENCE_RAG_ADMINS', 'admin')
    with TestClient(app, headers={'Authorization': 'Bearer a'}) as client:
        yield client


def test_conflict_receipt_and_replay(admin, tmp_path, monkeypatch):
    source(tmp_path/'a.pdf', '费用八百')
    monkeypatch.setattr(pdf_extract, '_recognize', lambda page:
                        OCRPage(1, '费用八十', (.999,), ((50, 101, 94, 112),), 300, 240))
    body = dict(filename='a.pdf', idempotency_key='ocr-dual', pdf_mode='dual',
                manifest=dict(corpus_id='demo', version_id='v1', source_kind='provided'))
    route = '/api/v2/ingest-jobs'
    assert admin.post(route, json=body, headers={'Authorization': 'Bearer b'}).status_code == 403
    result = admin.post(route, json=body)
    assert result.status_code == 202
    assert result.json()['pdf_extraction']['review_pages'] == [1]
    assert '费用' not in result.text
    assert admin.post(route, json=body).json() == result.json()
    c = app.state.catalog
    rev = result.json()['revision']
    review = json.loads(c.revision(rev)['manifest'])['pdf_extraction']['review']
    assert (review[0]['native_text'], review[0]['ocr_text']) == ('费用八百', '费用八十')
    assert c.get(rev, c.exact_documents(rev, '', doc_id='a')[0])['text'].strip() == '费用八百'


def test_no_ocr_and_non_pdf_receipts(admin, tmp_path, monkeypatch):
    def unavailable(page):
        raise ImportError('private-path')
    monkeypatch.setattr(pdf_extract, '_recognize', unavailable)
    source(tmp_path/'a.pdf')
    source(tmp_path/'b.pdf', '保留正文')
    (tmp_path/'c.txt').write_text('正常文字')
    def post(filename):
        return admin.post('/api/v2/ingest-jobs', json=dict(
            filename=filename, idempotency_key='request-' + filename[0], pdf_mode='dual',
            manifest=dict(corpus_id='demo', version_id='1', source_kind='doc', pdf_extraction={'old': True})))
    fail = post('a.pdf')
    assert fail.status_code == 422 and 'ocr_unavailable' in fail.text and 'private-path' not in fail.text
    partial = post('b.pdf')
    assert partial.status_code == 202 and partial.json()['pdf_extraction']['warnings'][0]['page'] == 1
    plain = post('c.txt')
    assert plain.status_code == 202 and 'pdf_extraction' not in plain.json()
    assert json.loads(app.state.catalog.revision(plain.json()['revision'])['manifest'])['pdf_extraction'] == {'old': True}


def test_legal_cli_and_attach(tmp_path, monkeypatch, capsys):
    db, path = tmp_path/'db', tmp_path/'legal.pdf'
    source(path)
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(doc_id='demo', title='Test', version_id='1',
                                        source_kind='pdf', verification_state='pending')))
    def recognize(page):
        return OCRPage(1, '第一条 示例正文。', (.99,), ((20, 40, 220, 65),), 300, 240)
    monkeypatch.setattr(pdf_extract, '_recognize', recognize)
    def run(cmd, *args):
        monkeypatch.setattr(sys, 'argv', ['legal-rag', cmd, '--db', str(db), '--revision', 'law',
                                         '--pdf', str(path), *args])
        cli.main('legal')
        return json.loads(capsys.readouterr().out)
    result = run('ingest', '--manifest', str(manifest))
    assert result['pdf_extraction']['supplemented_pages'] == [1]
    evidence = str(tmp_path/'proof.json')
    assert run('attach-legal-text', '--evidence', evidence)['matched_articles'] == 1
    c = Catalog(db)
    assert c.active() is None
    assert json.loads(c.revision('law')['manifest'])['verification_state'] == 'pending'
    assert '示例正文' in c.get('law', c.exact('law', '第一条')[0])['text']
    c.db.close()


def test_legal_external_ocr_keeps_prior_review_path(tmp_path, monkeypatch, capsys):
    db, path = tmp_path/'db', tmp_path/'source.pdf'
    source(path, '第一条 费用八百。')
    c = Catalog(db)
    c.stage_official_articles([dict(label='第一条', text='第一条', structure=[], locator={})],
                              dict(doc_id='d', title='demo', version_id='1',
                                   source_kind='pdf', verification_state='pending'), 'law')
    c.db.close()
    ocr = tmp_path/'precomputed.json'
    ocr.write_text(json.dumps({'pages': [{'text': '第一条 费用八十。'}]}))
    monkeypatch.setattr(pdf_extract, '_recognize', lambda page: pytest.fail('OCR must not run twice'))
    monkeypatch.setattr(sys, 'argv', ['legal-rag', 'attach-legal-text', '--db', str(db),
                                     '--revision', 'law', '--pdf', str(path), '--pdf-mode', 'dual',
                                     '--evidence', str(tmp_path/'receipt.json'), '--ocr', str(ocr)])
    cli.main('legal')
    assert json.loads(capsys.readouterr().out)['matched_articles'] == 1
    c = Catalog(db)
    manifest = json.loads(c.revision('law')['manifest'])
    assert manifest['ocr']['review_labels'] == ['第一条']
    assert manifest['text_verification_state'] == 'ocr_reconciled_review_required'
    c.db.close()


def test_legal_scan_restores_only_standalone_article_numbers(admin, tmp_path, monkeypatch):
    source(tmp_path/'a.pdf')
    text = '第一条\n维修需要工单。\n第二条\n原件交回。\n第一条规定的工单应留存。'
    monkeypatch.setattr(pdf_extract, '_recognize', lambda page:
                        OCRPage(1, text, (), (), 300, 240))
    response = admin.post('/api/v2/ingest-jobs', json={
        'filename': 'a.pdf', 'profile': 'legal', 'idempotency_key': 'scan-law',
        'manifest': dict(doc_id='demo', title='Test', version_id='1', source_kind='pdf')})
    assert response.status_code == 202
    c = app.state.catalog
    revision = response.json()['revision']
    assert json.loads(c.revision(revision)['manifest'])['verification_state'] == 'pending'
    rows = c.db.execute('SELECT label,text FROM units WHERE revision=? ORDER BY rowid', (revision,)).fetchall()
    assert [row['label'] for row in rows] == ['第一条', '第二条']
    assert '第一条规定的工单' in rows[1]['text']
