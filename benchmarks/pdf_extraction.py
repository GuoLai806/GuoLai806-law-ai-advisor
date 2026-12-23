"""Offline, same-input PDF extraction study. Run python -m benchmarks.pdf_extraction --help."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time
import unicodedata

import pymupdf as pdf

ROOT = Path(__file__).resolve().parents[1]
MODES = ('native', 'fallback', 'auto', 'dual')
SAMPLES = [
    ('设备报修指南', '电脑故障请联系维修中心。', '报修分机为八一二三。', '第十二页'),
    ('费用报销制度', '出差费用请提交原始票据。', '报销期限为三十天。', '第二十页'),
    ('图书借阅规则', '读者须使用借阅卡办理手续。', '借阅期限为十四天。', '第三十页'),
]
CASES = ('native', 'scan', 'image_margins', 'native_footer', 'duplicate', 'conflict',
         'blank', 'illustrated')


def draw_line(page, i, text, hidden=False):
    point = [(40, 44), (40, 105), (40, 145), (150, 212)][i]
    page.insert_text(point, text, fontname='china-s', fontsize=[21, 16, 16, 14][i],
                     render_mode=3 if hidden else 0)


def sample(case, lines):
    """Draw a PDF from literals. Its expected text does not use a PDF parser."""
    with pdf.open() as doc, pdf.open() as image:
        page = doc.new_page(width=375, height=240)
        canvas = image.new_page(width=375, height=240)
        if case != 'blank':
            for i, text in enumerate(lines):
                draw_line(canvas, i, text)
            if case == 'illustrated':
                stamp = image.new_page(width=40, height=30)
                stamp.draw_circle((20, 15), 7, fill=(0.2, 0.4, 0.9))
                page.insert_image(pdf.Rect(299, 160, 339, 190), pixmap=stamp.get_pixmap())
                canvas = image[0]
            clips = {'scan': [(0, 240)], 'image_margins': [(0, 65), (180, 240)],
                     'native_footer': [(0, 170)], 'duplicate': [(0, 240)], 'conflict': [(0, 240)]}
            for y, bottom in clips.get(case, []):
                bbox = pdf.Rect(0, y, 375, bottom)
                page.insert_image(bbox, pixmap=canvas.get_pixmap(clip=bbox, dpi=180))
            for i, text in enumerate(lines):
                if case == 'scan' or (case == 'image_margins' and i in (0, 3)) or (
                        case == 'native_footer' and i != 3):
                    continue
                if case == 'conflict' and i == 2:
                    text = text.replace('八', '九').replace('三十', '五十').replace('十四', '十五')
                draw_line(page, i, text, hidden=case in ('duplicate', 'conflict'))
        return doc.tobytes(garbage=4, deflate=True, no_new_id=True)


def panel():
    with pdf.open() as combined:
        for number, lines in enumerate(SAMPLES):
            for case in CASES:
                raw = sample(case, lines)
                with pdf.open(stream=raw, filetype='pdf') as one:
                    combined.insert_pdf(one)
                yield f'{case}-{number}', case, raw, [lines if case != 'blank' else ()]
        yield 'combined', 'combined', combined.tobytes(no_new_id=True), [
            lines if case != 'blank' else () for lines in SAMPLES for case in CASES]
    with pdf.open(next((ROOT / 'main-system').glob('*民法典*.pdf'))) as civil:
        for i in (0, 10, 31, 63):
            page = civil[i]
            reference = [(page.get_text(),)]
            with pdf.open() as one:
                one.insert_pdf(civil, from_page=i, to_page=i)
                yield f'civil-{i+1}', 'civil', one.tobytes(no_new_id=True), reference
            if not i:
                with pdf.open() as scan:
                    image = scan.new_page(width=page.rect.width, height=page.rect.height)
                    image.insert_image(page.rect, pixmap=page.get_pixmap(dpi=180))
                    yield 'civil-scan-1', 'civil_scan', scan.tobytes(no_new_id=True), reference


def normalized(s):
    return ''.join(unicodedata.normalize('NFKC', s).split())


def distance(a, b):
    if a == b:
        return 0
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(prev[j]+1, curr[-1]+1, prev[j-1]+(x != y)))
        prev = curr
    return prev[-1]


def compare(lines, got, public):
    truth, text = normalized(''.join(lines)), normalized(got)
    row = dict(chars=len(truth), received=len(text), edits=distance(truth, text),
               reference_sha256=sha256(truth.encode()).hexdigest(),
               output_sha256=sha256(text.encode()).hexdigest())
    if not public:
        row.update(truth=lines, result=got)
        if lines:
            title, body1, body2, footer = map(normalized, lines)
            row.update(title=title in text, body=body1+body2 in text, footer=footer in text,
                       duplicate=any(text.count(normalized(s)) > 1 for s in lines))
    return row


def run_trial(item, mode, repeat):
    from evidence_rag.pdf_extract import extract_pdf
    name, case, path, expected, digest = item
    report, pages, error = {}, [], None
    started = time.perf_counter_ns()
    try:
        pages, report = extract_pdf(path.read_bytes(), mode=mode)
    except Exception as exc:
        error = type(exc).__name__
    ms = round((time.perf_counter_ns() - started) * 1e-6, 3)
    if len(pages) != len(expected):
        error = error or 'page_count_mismatch'
    public = case.startswith('civil')
    reviews = report.get('review', [])
    if public:
        reviews = [dict(page=v['page'], reason=v['reason']) for v in reviews]
    return dict(name=name, case=case, mode=mode, repeat=repeat, sha256=digest, ms=ms, error=error,
                ocr_pages=report.get('ocr_pages', []), warnings=report.get('warnings', []),
                review=reviews, sources=report.get('pages', []),
                results=[compare(lines, pages[i] if i < len(pages) else '', public)
                         for i, lines in enumerate(expected)])


def summarize(rows):
    times = sorted(row['ms'] for row in rows)
    results = [r for row in rows for r in row['results']]
    chars = sum(r['chars'] for r in results)
    edits = sum(r['edits'] for r in results)
    return dict(n=len(rows), pages=len(results), ms_total=round(sum(times), 3),
                ms_p50=statistics.median(times), ms_p95=times[math.ceil(.95*len(times))-1],
                ms_max=max(times), ocr_attempts=sum(len(row['ocr_pages']) for row in rows),
                failed=sum(row['error'] is not None for row in rows),
                warnings=dict(Counter(v['reason'] for row in rows for v in row['warnings'])),
                reviews=sum(len(row['review']) for row in rows),
                reviewed_pages=sum(len({v['page'] for v in row['review']}) for row in rows),
                chars=chars, edits=edits, cer=edits/chars if chars else None,
                exact=sum(r['edits']==0 for r in results), scored_fields=sum('title' in r for r in results),
                **{k: sum(r.get(k, False) for r in results)
                   for k in ('title', 'body', 'footer', 'duplicate')})


def aggregate(rows):
    result = {}
    groups = {'synthetic_no_conflict': set(CASES)-{'conflict'},
              'single_page_all': set(CASES)|{'civil', 'civil_scan'},
              **{case: {case} for case in (*CASES, 'civil', 'civil_scan', 'combined')}}
    for group, cases in groups.items():
        result[group] = {mode: summarize([r for r in rows if r['case'] in cases and r['mode'] == mode])
                         for mode in MODES}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    versions = {k: importlib.metadata.version(k) for k in ('paddlepaddle','paddleocr','PyMuPDF')}
    files = [Path(__file__).resolve(), ROOT/'evidence_rag/pdf_extract.py', ROOT/'evidence_rag/ocr.py',
             next((ROOT/'main-system').glob('*民法典*.pdf'))]
    identity = dict(machine=platform.machine(), system=platform.system(), python=platform.python_version(),
                    omp=os.environ.get('OMP_NUM_THREADS'), versions=versions,
                    sha256={str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in files})
    (args.out/'identity.json').write_text(json.dumps(identity, indent=2, ensure_ascii=False)+'\n')
    with tempfile.TemporaryDirectory(dir=ROOT/'work') as tmp, (args.out/'trials.jsonl').open('x') as out:
        items = []
        for name, case, raw, truth in panel():
            path = Path(tmp)/(name+'.pdf')
            path.write_bytes(raw)
            items.append((name, case, path, truth, sha256(raw).hexdigest()))
        def measure(item, mode, repeat):
            trial = run_trial(item, mode, repeat)
            print(json.dumps(trial, ensure_ascii=False), file=out, flush=True)
            return trial
        cold = measure(next(i for i in items if i[0]=='scan-0'), 'auto', 'cold')
        print('Cold', cold['ms'], cold['warnings'], flush=True)
        rows = []
        for repeat in (1, 2):
            singles = [i for i in items if i[1] != 'combined']
            schedule = [(item, m) for item in singles for m in MODES]
            if repeat == 2:
                schedule.reverse()
            for item, mode in schedule:
                rows.append(measure(item, mode, repeat))
                if len(rows)%16 == 0:
                    print('Completed', len(rows), item[0], flush=True)
        combined = next(i for i in items if i[1]=='combined')
        for mode in MODES:
            trial = measure(combined, mode, 'multi')
            print('Combined', mode, trial['ms'], flush=True)
            rows.append(trial)
    (args.out/'summary.json').write_text(json.dumps(aggregate(rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
