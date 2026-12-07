"""Render cited highlighted regions to portable PNG files from registered copies."""
from __future__ import annotations

import io
import math
from pathlib import Path

from kdb_tools import media as M
from kdb_tools.ground import iou
from pypdf import PdfReader
import pypdfium2 as pdfium


class DisplayError(ValueError):
    pass


def _annotated_bytes(ctx, citation):
    for row in M.annotated_copies(ctx.lake, citation.sha256):
        data = M.fetch(ctx.store, row)
        if isinstance(data, str):
            continue
        try:
            reader = PdfReader(io.BytesIO(data))
            if not 1 <= citation.page <= len(reader.pages):
                continue
            for raw in reader.pages[citation.page - 1].get('/Annots', []):
                annotation = raw.get_object()
                box = annotation.get('/Rect')
                if annotation.get('/Subtype') == '/Highlight' and box is not None:
                    if iou(list(map(float, box)), citation.bbox) >= 0.5:
                        return data
        except (ValueError, KeyError, TypeError):
            continue
    raise DisplayError(f'No registered annotated copy contains citation [{citation.number}] highlight.')


def render_regions(ctx, citations, output: Path, *, dpi: int = 144) -> list[Path]:
    """Use PDFium's page→bitmap conversion, including intrinsic rotation/crop boxes."""
    if not 72 <= dpi <= 300:
        raise DisplayError('Display resolution must be 72..300 dpi.')
    output = Path(output)
    paths = []
    for citation in citations:
        box = citation.bbox
        if citation.page is None or box is None or len(box) != 4 or not all(math.isfinite(v) for v in box):
            raise DisplayError('Evidence display requires a PDF page and finite four-coordinate bbox.')
        if box[2] <= box[0] or box[3] <= box[1]:
            raise DisplayError('Evidence bbox must have positive width and height.')
        data = _annotated_bytes(ctx, citation)
        with pdfium.PdfDocument(data) as document:
            page = document[citation.page - 1]
            bitmap = None
            try:
                if max(page.get_size()) * dpi / 72 > 12000:
                    raise DisplayError('PDF page is too large to render safely at this resolution.')
                bitmap = page.render(scale=dpi / 72, draw_annots=True)
                converter = bitmap.get_posconv(page)
                points = [converter.to_bitmap(x, y) for x in (box[0], box[2]) for y in (box[1], box[3])]
                padding = 12
                left = max(0, math.floor(min(x for x, y in points)) - padding)
                top = max(0, math.floor(min(y for x, y in points)) - padding)
                right = min(bitmap.width, math.ceil(max(x for x, y in points)) + padding)
                bottom = min(bitmap.height, math.ceil(max(y for x, y in points)) + padding)
                if right <= left or bottom <= top:
                    raise DisplayError('The cited evidence lies outside the rendered page.')
                image = bitmap.to_pil().crop((left, top, right, bottom)).convert('RGB')
                output.mkdir(parents=True, exist_ok=True)
                path = output / f'citation-{citation.number}-{citation.sha256[:12]}-p{citation.page}.png'
                image.save(path)
                image.close()
                paths.append(path)
            finally:
                if bitmap is not None:
                    bitmap.close()
                page.close()
    return paths


def show_inline(path: Path) -> bool:
    """Display in iTerm2/Kitty when detected; the caller always prints the PNG path too."""
    import base64
    import os
    import sys
    if not sys.stdout.isatty():
        return False
    data = base64.b64encode(Path(path).read_bytes()).decode('ascii')
    if os.environ.get('TERM_PROGRAM') == 'iTerm.app':
        name = base64.b64encode(Path(path).name.encode('utf-8')).decode('ascii')
        print(f'\033]1337;File=name={name};inline=1:{data}\a', end='', flush=True)
        return True
    if os.environ.get('KITTY_WINDOW_ID'):
        chunks = [data[i:i + 4096] for i in range(0, len(data), 4096)]
        for i, chunk in enumerate(chunks):
            more = int(i + 1 < len(chunks))
            options = f'a=T,f=100,t=d,m={more}' if i == 0 else f'm={more}'
            print(f'\033_G{options};{chunk}\033\\', end='', flush=True)
        return True
    return False
