"""Stable IDs from the reference photo, checked against each new detection."""
from pathlib import Path
import sys
import numpy as np
from vision import Rectifier, find_paper, image_in, saved_mode

ROOT = (Path(sys.executable).resolve().parent if getattr(sys,'frozen',False)
        else Path(__file__).resolve().parents[2])


def latest():
    tables = list((ROOT / '平面标定记录').glob('*/table.npz'))
    if not tables:
        raise FileNotFoundError('没有已保存的 A4 平面标定。')
    return max(tables, key=lambda p: p.stat().st_mtime).parent


def load_reference(folder):
    table = folder / 'table.npz'
    rect = Rectifier(folder / 'intrinsic.npz', table)
    frame = rect(image_in(folder / '原图.png'))
    hits, _ = find_paper(frame, preview_mode=saved_mode(table), confirmations=rect.confirmations)
    return frame, sorted(hits, key=lambda h: (h.center[1], h.center[0]))


def match(reference, hits, tolerance=5.0):
    """Reject ambiguous matches. Never renumber based on fluctuating live positions."""
    result = {}
    for number, ref in enumerate(reference, 1):
        choices = [h for h in hits if h.kind == ref.kind and
                   np.linalg.norm(h.center - ref.center) <= tolerance]
        if len(choices) == 1:
            result[number] = choices[0]
    ids = [id(hit) for hit in result.values()]
    return {n:h for n,h in result.items() if ids.count(id(h)) == 1}
