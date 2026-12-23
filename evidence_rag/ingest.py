"""Neutral input adapters. Each document retains its ID, source and character locators."""
import hashlib, json, os, stat
from pathlib import Path

def pdf_pages(raw, mode, manifest):
    from .pdf_extract import extract_pdf
    pages, report = extract_pdf(raw, mode=mode)
    if not any(page.strip() for page in pages):
        reasons = sorted({w['reason'] for w in report['warnings']})
        raise ValueError('PDF has no extractable text: ' + (', '.join(reasons) or 'empty pages'))
    # Ordinary native imports keep their existing idempotency fingerprint.
    if report['ocr_pages'] or report['warnings'] or report['review']:
        manifest['pdf_extraction'] = report
    return pages


def legal_pdf_pages(raw, mode, manifest):
    """OCR may return the article number and body in separate boxes."""
    from .catalog import ARTICLE
    pages = pdf_pages(raw, mode, manifest)
    for info in manifest.get('pdf_extraction', {}).get('pages', []):
        if info['source'] != 'ocr':
            continue
        index = info['page'] - 1
        lines = pages[index].split('\n')
        separators = ['\n'] * (len(lines)-1) + ['']
        for i in range(len(lines) - 1):
            # Change only the separator, preserving offsets and intra-article references.
            if ARTICLE.fullmatch(lines[i] + ' ') and lines[i+1].strip() and not ARTICLE.match(lines[i+1] + ' '):
                separators[i] = ' '
        pages[index] = ''.join(line + sep for line, sep in zip(lines, separators))
    return pages


def pdf_receipt(manifest):
    """Keep OCR alternatives in the local catalog, out of logs and HTTP responses."""
    report = manifest.get('pdf_extraction')
    if not report:
        return {}
    return {'pdf_extraction': {
        'mode': report['mode'], 'page_count': report['page_count'],
        'ocr_pages': report['ocr_pages'],
        'supplemented_pages': [p['page'] for p in report['pages'] if p['added_lines']],
        'review_pages': sorted({r['page'] for r in report['review']}),
        'warnings': [{'page': w['page'], 'reason': w['reason']} for w in report['warnings']],
    }}


def load_documents(path, fmt='auto', doc_id=None, title=None, source_url=None, *, pdf_mode='auto'):
    path=Path(path)
    if path.stat().st_size>100_000_000: raise ValueError('input exceeds 100 MB')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as source:
        info=os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode): raise ValueError('input must be a regular file')
        if info.st_size>100_000_000: raise ValueError('input exceeds 100 MB')
        raw=source.read(100_000_001)
    if len(raw)>100_000_000: raise ValueError('input exceeds 100 MB')
    return parse_documents(raw, path, fmt, doc_id, title, source_url, pdf_mode=pdf_mode)


def parse_documents(raw, path, fmt='auto', doc_id=None, title=None, source_url=None, *, pdf_mode='auto'):
    """Parse bytes already checked by the CLI or the admin HTTP endpoint."""
    if fmt=='auto':fmt={'.jsonl':'jsonl','.txt':'text','.md':'text','.pdf':'pdf'}.get(path.suffix.lower(),'')
    provenance={'source_sha256':hashlib.sha256(raw).hexdigest(),'input_format':fmt}
    if fmt=='jsonl':
        documents=[]
        for line_no,line in enumerate(raw.decode('utf-8-sig').splitlines(),1):
            if not line.strip(): continue
            try: row=json.loads(line)
            except json.JSONDecodeError as exc: raise ValueError(f'invalid JSONL line {line_no}') from exc
            if not isinstance(row,dict): raise ValueError(f'JSONL line {line_no} must be an object')
            documents.append(row)
    elif fmt=='text':
        documents=[{'_id':doc_id or path.stem,'title':title or path.name,'text':raw.decode('utf-8-sig'),'source_url':source_url}]
    elif fmt=='pdf':
        pages=pdf_pages(raw, pdf_mode, provenance)
        text='';ranges=[]
        for index,page in enumerate(pages,1):
            if text:text+='\n\n'
            start=len(text);text+=page;ranges.append({'page':index,'start':start,'end':len(text)})
        documents=[{'_id':doc_id or path.stem,'title':title or path.name,'text':text,'source_url':source_url,'page_ranges':ranges}]
    else: raise ValueError('format must be jsonl, text, or pdf')
    return documents,provenance
