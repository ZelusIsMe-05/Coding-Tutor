#!/usr/bin/env python3
"""Merge results from a Colab/Kaggle run (or a teammate) into output_gen/ without losing anything.

.jsonl files are merged line by line (lines already present are skipped), so runs of different people or
sessions add up instead of overwriting each other. Other files are copied only when missing. Afterwards run
`python freerun/make_split.py build` to refresh dataset/.

  python freerun/merge_results.py path/to/unzipped_results            # into output_gen/
  python freerun/merge_results.py results.zip --dst output_gen --dry-run
"""

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIRS = ("dialogue", "student_posttest")


def find_root(src):
    """The folder that holds dialogue/ (the zip or folder may wrap it in output/ or similar)."""
    for p in [src, *sorted(src.rglob("*"))]:
        if p.is_dir() and any((p / d).is_dir() for d in RESULT_DIRS):
            return p
    raise SystemExit(f"no dialogue/ or student_posttest/ folder under {src}")


def merge(src, dst, dry_run):
    added_lines, new_files = 0, 0
    for d in RESULT_DIRS:
        for f in sorted((src / d).rglob("*")) if (src / d).is_dir() else []:
            if not f.is_file():
                continue
            target = dst / f.relative_to(src)
            if f.suffix == ".jsonl" and target.exists():
                have = set(target.read_text(encoding="utf-8").splitlines())
                new = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip() and ln not in have]
                if new and not dry_run:
                    with open(target, "a", encoding="utf-8") as fw:
                        fw.write("\n".join(new) + "\n")
                added_lines += len(new)
            elif not target.exists():
                if not dry_run:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, target)
                new_files += 1
    print(f"{'would add' if dry_run else 'added'} {added_lines} lines to existing .jsonl files and "
          f"{new_files} new files into {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="results folder or .zip")
    ap.add_argument("--dst", default=str(ROOT / "output_gen"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    src = Path(args.src)
    if src.suffix == ".zip":
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(src) as zf:
                zf.extractall(tmp)
            merge(find_root(Path(tmp)), Path(args.dst), args.dry_run)
    else:
        merge(find_root(src), Path(args.dst), args.dry_run)
    print("next: python freerun/make_split.py build")


if __name__ == "__main__":
    main()
