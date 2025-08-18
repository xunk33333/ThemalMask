#!/usr/bin/env python3
"""Check the number of generated .pl files in each case directory."""

from pathlib import Path

cases_root = Path(__file__).resolve().parent.parent / "atplace" / "cases"

def check_pl_files():
    for case_dir in sorted(cases_root.iterdir()):
        if not case_dir.is_dir():
            continue
            
        case_name = case_dir.name
        print(f"\nChecking {case_name}:")
        
        # Check intpsize file
        intpsize_path = case_dir / f"{case_name}.intpsize"
        if not intpsize_path.exists():
            print(f"  ❌ Missing {case_name}.intpsize")
            continue
        else:
            print(f"  ✅ Found {case_name}.intpsize")
        
        # Count pl files
        pl_files = list(case_dir.glob(f"{case_name}_*.pl"))
        print(f"  Generated {len(pl_files)}/20 pl files")
        
        # Find missing numbers
        generated = {int(f.stem.split('_')[-1]) for f in pl_files}
        missing = sorted(set(range(1, 21)) - generated)
        if missing:
            print(f"  Missing files: {missing}")

if __name__ == "__main__":
    check_pl_files()
