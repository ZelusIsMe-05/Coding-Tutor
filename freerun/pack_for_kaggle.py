#!/usr/bin/env python3
"""Zip what the Kaggle notebooks need (code, prompt templates, generated tasks) into one file
to upload as a private Kaggle dataset.

Usage (from the Coding-Tutor folder, after `python datagen/validate.py build`):
  python freerun/pack_for_kaggle.py
  -> freerun/dist/coding_tutor_bundle.zip
"""

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ["traver", "prompt/template", "config", "freerun", "requirements.txt"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", "dist", "logs", "state", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".pyc", ".so"}


def add_tree(zf, src, arcname):
    src = Path(src)
    if src.is_file():
        zf.write(src, arcname)
        return 1
    count = 0
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if any(part in SKIP_DIRS for part in rel.parts) or p.suffix in SKIP_SUFFIXES or not p.is_file():
            continue
        zf.write(p, f"{arcname}/{rel.as_posix()}")
        count += 1
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks-dir", type=Path, default=ROOT / "datagen" / "tasks")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "datagen" / "out",
                    help="folder with prompt_elements_gen.jsonl and metadata_gen.jsonl")
    ap.add_argument("--output", type=Path, default=ROOT / "freerun" / "dist" / "coding_tutor_bundle.zip")
    ap.add_argument("--include-output", type=Path, default=None,
                    help="results of earlier runs (a folder with dialogue/, student_posttest/, ...), shipped as "
                         "output/ so that the notebook continues from them instead of starting over")
    args = ap.parse_args()

    for name in ("prompt_elements_gen.jsonl", "metadata_gen.jsonl"):
        if not (args.out_dir / name).exists():
            raise SystemExit(f"{args.out_dir / name} is missing: run `python datagen/validate.py build` first")
    if not args.tasks_dir.is_dir():
        raise SystemExit(f"{args.tasks_dir} is missing: the post-test runs the tests of these tasks")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as zf:
        n = 0
        for rel in CODE:
            n += add_tree(zf, ROOT / rel, rel)
        n += add_tree(zf, args.out_dir / "prompt_elements_gen.jsonl", "datagen/out/prompt_elements_gen.jsonl")
        n += add_tree(zf, args.out_dir / "metadata_gen.jsonl", "datagen/out/metadata_gen.jsonl")
        n += add_tree(zf, args.tasks_dir, "datagen/tasks")
        if args.include_output:
            if not args.include_output.is_dir():
                raise SystemExit(f"{args.include_output} is not a folder")
            # only what the notebook resumes from; verifier_data is rebuilt from all dialogues (its fold
            # split would not contain the new tasks), and models are not needed for dialogues
            for sub in ("dialogue", "student_posttest"):
                if (args.include_output / sub).is_dir():
                    n += add_tree(zf, args.include_output / sub, f"output/{sub}")
    with open(args.out_dir / "prompt_elements_gen.jsonl", encoding="utf-8") as f:
        n_tasks = sum(1 for line in f if line.strip())
    size = args.output.stat().st_size / 1e6
    print(f"wrote {args.output} ({n} files, {n_tasks} tasks, {size:.1f} MB)")


if __name__ == "__main__":
    main()
