"""Page-aware PDF ingestion. OCR supplements missing regions; disagreement stays visible."""
from functools import lru_cache
import os
from pathlib import Path
import re
from threading import Lock
import unicodedata

from .ocr import paddleocr_pages

MODES = ('native', 'fallback', 'auto', 'dual')
_predict_lock = Lock()


@lru_cache(maxsize=1)
def _local_engine(root):
    """Explicit local weights only. Do not fetch models while importing a user's PDF."""
    options = {}
    for task, name in (
        ('text_detection', 'PP-OCRv6_medium_det'),
        ('text_recognition', 'PP-OCRv6_medium_rec'),
        ('textline_orientation', 'PP-LCNet_x1_0_textline_ori'),
    ):
        path = root / name
        if not (path / 'inference.pdiparams').is_file():
            raise FileNotFoundError('PaddleOCR weights missing under EVIDENCE_RAG_OCR_MODEL_DIR')
        options[task + '_model_name'] = name
        options[task + '_model_dir'] = str(path)
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
    from paddleocr import PaddleOCR
    return PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False,
                     use_textline_orientation=True, device='cpu', **options)


def _recognize(page):
    import pymupdf
    root = Path(os.environ.get('EVIDENCE_RAG_OCR_MODEL_DIR', '~/.paddlex/official_models')).expanduser()
    # A single predictor cannot safely process concurrent API requests.
    with _predict_lock:
        engine = _local_engine(root)
        scale = min(200 / 72, 3200 / max(page.rect.width, page.rect.height))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        pages, _ = paddleocr_pages([pix.tobytes('png')], engine=engine)
        return pages[0]


def _clean(text):
    # Keep paragraph boundaries and punctuation, including Chinese list markers.
    return re.sub(r'[ \t\u3000]+\n', '\n', text.replace('\r\n', '\n').replace('\r', '\n'))


def _key(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def _merge(page, textpage, native, ocr, review):
    """Compare on the rendered page, leaving existing text and reading order intact."""
    import pymupdf
    if not native.strip():
        return _clean(ocr.text), len(ocr.text.splitlines())
    # PyMuPDF text boxes use unrotated coordinates; OCR sees the rotated pixmap.
    boxes = []
    for block in textpage.extractDICT()['blocks']:
        for line in block.get('lines', ()):
            text = ''.join(span['text'] for span in line['spans'])
            boxes.append((pymupdf.Rect(line['bbox']) * page.rotation_matrix, text))
    additions = []
    for i, text in enumerate(ocr.text.splitlines()):
        if not text.strip():
            continue
        box = ocr.boxes[i] if i < len(ocr.boxes) else ()
        if len(box) < 4:
            review.append(dict(page=page.number+1, reason='missing_ocr_position',
                               native_text=native, ocr_text=text))
            continue
        xs, ys = box[::2], box[1::2]
        sx, sy = page.rect.width / ocr.width, page.rect.height / ocr.height
        rect = pymupdf.Rect(min(xs)*sx, min(ys)*sy, max(xs)*sx, max(ys)*sy)
        # Prefer the strongest overlap: many fonts' native boxes extend into adjacent lines.
        matches = [((rect & b).get_area() / max(1, min(rect.get_area(), b.get_area())), s)
                   for b, s in boxes if s.strip() and rect.intersects(b)]
        overlap, original = max(matches, default=(0, ''))
        if overlap >= 0.5:
            if _key(original) != _key(text):
                review.append(dict(page=page.number+1, reason='text_conflict',
                                   native_text=original, ocr_text=text))
            continue
        additions.append((rect.y0, rect.x0, text))
    if not additions:
        return native, 0
    lines = native.split('\n')
    for y, x, text in sorted(additions, reverse=True):
        index = next((i for i,(b,_) in enumerate(boxes) if b.y0 > y), len(boxes))
        lines.insert(index, text)
    return _clean('\n'.join(lines)), len(additions)


def extract_pdf(raw: bytes, mode='auto') -> tuple[list[str], dict]:
    """Return one string per page and a deterministic, private diagnostic report."""
    import pymupdf
    if mode not in MODES:
        raise ValueError('PDF mode must be native, fallback, auto or dual')
    pages = []
    report = dict(mode=mode, pages=[], ocr_pages=[], review=[], warnings=[])
    with pymupdf.open(stream=raw, filetype='pdf') as doc:
        for page in doc:
            number = page.number + 1
            try:
                layer = page.get_textpage(flags=pymupdf.TEXTFLAGS_TEXT)
                native = _clean(layer.extractText())
            except Exception as exc:
                layer, native = None, ''
                report['warnings'].append(dict(page=number, reason='native_failed',
                                               error_type=type(exc).__name__))
            empty = not native.replace('\ufffd', '').strip()
            attempt = mode == 'dual' or (mode != 'native' and empty)
            if mode == 'auto' and not empty:
                try:
                    attempt = '\ufffd' in native or bool(page.get_image_info())
                except Exception as exc:
                    report['warnings'].append(dict(page=number, reason='image_check_failed',
                                                   error_type=type(exc).__name__))
                    attempt = True
            text, added = ('' if empty else native), 0
            if attempt:
                report['ocr_pages'].append(number)
                try:
                    ocr = _recognize(page)
                    if not ocr.text.strip():
                        report['warnings'].append(dict(page=number, reason='ocr_no_text'))
                    else:
                        text, added = _merge(page, layer, text, ocr, report['review'])
                except (ImportError, FileNotFoundError):
                    report['warnings'].append(dict(page=number, reason='ocr_unavailable'))
                except Exception as exc:
                    # Do not expose model paths, user text or provider errors in the public log.
                    report['warnings'].append(dict(page=number, reason='ocr_failed',
                                                   error_type=type(exc).__name__))
            source = ('ocr' if empty else 'mixed') if added else ('empty' if empty else 'native')
            report['pages'].append(dict(page=number, source=source, added_lines=added))
            pages.append(text)
    report['page_count'] = len(pages)
    return pages, report
