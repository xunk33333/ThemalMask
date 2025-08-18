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
from typing import Dict, Iterable, Tuple, Optional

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


def read_intpsize(intpsize_path: Path) -> int:
    """Read the boundary size from .intpsize file."""
    with intpsize_path.open() as f:
        return int(float(f.readline().strip()))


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


def generate_layout(modules: Dict[str, Tuple[int, int]], side: int) -> Optional[Dict[str, Tuple[int, int, int, int]]]:
    """Attempt to place all modules within a square of side length ``side``.

    Returns the placement mapping ``{name: (x, y, width, height)}`` on success.
    If placement fails, returns ``None``.
    """
    placements: Dict[str, Tuple[int, int, int, int]] = {}
    rects: list[Tuple[int, int, int, int]] = []
    
    # Sort modules by area (largest first) to improve placement success
    sorted_modules = sorted(modules.items(), key=lambda x: x[1][0]*x[1][1], reverse=True)
    
    for name, (w, h) in sorted_modules:
        placed = False
        for attempt in range(5000):  # further increased attempts
            # Try original orientation first, then rotated
            for rotated in [False, True]:
                curr_w, curr_h = (h, w) if rotated else (w, h)
                
                # Try different positions
                x = random.randint(0, max(0, side - curr_w))
                y = random.randint(0, max(0, side - curr_h))
                rect = (x, y, x + curr_w, y + curr_h)
                
                if not overlap(rect, rects):
                    placements[name] = (x, y, curr_w, curr_h)
                    rects.append(rect)
                    placed = True
                    break
            if placed:
                break
                
        if not placed:
            return None
            
    return placements


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def main(cases_root: Path = default_cases_root, layouts_per_case: int = 20) -> None:
    random.seed()
    for case_dir in sorted(p for p in cases_root.iterdir() if p.is_dir()):
        case_name = case_dir.name
        # if not case_name.__eq__("Case5"):
        #     continue
        blocks_path = case_dir / f"{case_name}.blocks"
        intpsize_path = case_dir / f"{case_name}.intpsize"
        
        if not blocks_path.exists():
            continue
            
        # Read boundary size from .intpsize file
        if not intpsize_path.exists():
            print(f"Warning: {intpsize_path} not found, skipping case {case_name}")
            continue
            
        modules = parse_blocks(blocks_path)
        # Calculate required boundary size considering:
        # 1. Base size from .intpsize
        # 2. Total module area * 2.5 (empirical factor)
        # 3. Maximum module dimension * 4
        base_side = read_intpsize(intpsize_path)
        total_area = sum(w * h for w, h in modules.values())
        min_side_from_area = int(math.sqrt(total_area * 2.5))
        max_module_dim = max(max(w, h) for w, h in modules.values())
        min_side_from_max_dim = max_module_dim * 4
        
        # side = max(base_side, min_side_from_area, min_side_from_max_dim)
        side = base_side
        
        for i in range(1, layouts_per_case + 1):
            placement = generate_layout(modules, side)
            if placement is None:
                print(f"Warning: Failed to generate layout for {case_name}_{i}")
                continue
                
            pl_path = case_dir / f"{case_name}_{i}_new.pl"
            with pl_path.open("w") as f:
                for name, (x, y, w, h) in placement.items():
                    f.write(f"{name}\t{x}\t{y}\t{w}\t{h}\n")


if __name__ == "__main__":
    for _ in range(100):  # Retry up to 100 times
        main()
