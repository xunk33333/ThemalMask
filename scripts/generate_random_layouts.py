#!/usr/bin/env python3
"""Generate multiple random non-overlapping layouts for each case.

For every case directory under ``atplace/cases``, this script reads the
``*.blocks`` file to obtain module sizes and then produces ``20`` random
layouts that guarantee modules do not overlap.  Each layout is written to a
``*.pl`` file in the same directory.

The output files are named ``<case>_<i>.pl`` where ``i`` ranges from ``1`` to
``20``.
"""

from __future__ import annotations

import math
import os
import random
import re
from pathlib import Path
from typing import Dict, Iterable, Tuple

# Root directory containing case folders
default_cases_root = Path(__file__).resolve().parent.parent / "atplace" / "cases"


# ---------------------------------------------------------------------------
# Parsing utilities
# ---------------------------------------------------------------------------

def parse_blocks(blocks_path: Path) -> Dict[str, Tuple[int, int]]:
    """Parse a ``.blocks`` file to extract module sizes.

    Returns a mapping from module name to ``(width, height)``.
    """

    modules: Dict[str, Tuple[int, int]] = {}
    pattern = re.compile(r"\((\d+),\s*(\d+)\)")
    with blocks_path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("Num"):
                continue
            coords = pattern.findall(line)
            if not coords:
                continue
            xs = [int(x) for x, _ in coords]
            ys = [int(y) for _, y in coords]
            width = max(xs) - min(xs)
            height = max(ys) - min(ys)
            name = line.split()[0]
            modules[name] = (width, height)
    return modules


# ---------------------------------------------------------------------------
# Layout generation
# ---------------------------------------------------------------------------

def overlap(rect: Tuple[int, int, int, int], others: Iterable[Tuple[int, int, int, int]]) -> bool:
    """Check whether ``rect`` overlaps any rectangle in ``others``."""

    x1, y1, x2, y2 = rect
    for ox1, oy1, ox2, oy2 in others:
        if not (x2 <= ox1 or x1 >= ox2 or y2 <= oy1 or y1 >= oy2):
            return True
    return False


def generate_layout(modules: Dict[str, Tuple[int, int]], side: int) -> Dict[str, Tuple[int, int]] | None:
    """Attempt to place all modules within a square of side length ``side``.

    Returns the placement mapping ``{name: (x, y)}`` on success.  If placement
    fails (i.e. cannot find a non-overlapping position for some module after
    sufficient attempts) ``None`` is returned.
    """

    placements: Dict[str, Tuple[int, int]] = {}
    rects: list[Tuple[int, int, int, int]] = []
    for name, (w, h) in modules.items():
        for _ in range(1000):  # maximum attempts per module
            x = random.randint(0, max(0, side - w))
            y = random.randint(0, max(0, side - h))
            rect = (x, y, x + w, y + h)
            if not overlap(rect, rects):
                placements[name] = (x, y)
                rects.append(rect)
                break
        else:
            return None  # failed to place this module
    return placements


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def main(cases_root: Path = default_cases_root, layouts_per_case: int = 20) -> None:
    random.seed()
    for case_dir in sorted(p for p in cases_root.iterdir() if p.is_dir()):
        case_name = case_dir.name
        blocks_path = case_dir / f"{case_name}.blocks"
        if not blocks_path.exists():
            continue
        modules = parse_blocks(blocks_path)
        total_area = sum(w * h for w, h in modules.values())
        side = int(math.sqrt(total_area) * 2)  # initial canvas size
        for i in range(1, layouts_per_case + 1):
            placement = None
            attempt_side = side
            while placement is None:
                placement = generate_layout(modules, attempt_side)
                if placement is None:
                    attempt_side = int(attempt_side * 1.2)  # enlarge canvas and retry
            pl_path = case_dir / f"{case_name}_{i}.pl"
            with pl_path.open("w") as f:
                for name, (x, y) in placement.items():
                    f.write(f"{name}\t{x}\t{y}\n")


if __name__ == "__main__":
    main()
