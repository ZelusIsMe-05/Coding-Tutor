#!/usr/bin/env python3
"""Drive the Kaggle notebooks from the command line (Kaggle CLI), instead of the web UI.

Needs `pip install kaggle` and an API token in ~/.kaggle/access_token
(kaggle.com -> Settings -> API -> Generate New Token). Internet in notebooks needs a
phone-verified Kaggle account.

  python freerun/kaggle_run.py upload                      # pack code + tasks, create/update the private dataset
  python freerun/kaggle_run.py push freerun/kaggle/kaggle_1_dialogue_posttest.ipynb \
         --set LIMIT=0 --set 'OWNERS=[1]' --set 'TUTOR_MODEL="qwen2.5:7b-instruct"'
  python freerun/kaggle_run.py status coding-tutor-dialogue
  python freerun/kaggle_run.py logs coding-tutor-dialogue
  python freerun/kaggle_run.py output coding-tutor-dialogue   # -> kaggle_output/coding-tutor-dialogue/
  python freerun/kaggle_run.py quota

`push` copies the notebook, replaces the CONFIG lines given with --set, and runs it as a new
version on GPU T4 x2 with Internet on. `--resume` adds the notebook's own previous output as an
input, so a run that hit the 12-hour limit continues where it stopped.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "freerun" / "dist"
DATASET_SLUG = "coding-tutor-bundle"
SLUGS = {"kaggle_1_dialogue_posttest.ipynb": "coding-tutor-dialogue",
         "kaggle_2_train_verifier.ipynb": "coding-tutor-verifier"}


def kaggle_exe():
    exe = shutil.which("kaggle")
    if exe:
        return exe
    scripts = Path(sys.executable).parent / ("Scripts" if sys.platform == "win32" else "")
    for name in ("kaggle.exe", "kaggle"):
        if (scripts / name).exists():
            return str(scripts / name)
    sys.exit("Kaggle CLI not found: python -m pip install kaggle")


def kaggle(*args, check=True, capture=False):
    cmd = [kaggle_exe(), *map(str, args)]
    proc = subprocess.run(cmd, text=True, capture_output=capture)
    if check and proc.returncode != 0:
        sys.exit(f"failed: kaggle {' '.join(map(str, args))}\n{proc.stderr or ''}")
    return proc


def username():
    out = kaggle("config", "view", capture=True).stdout
    m = re.search(r"username:\s*(\S+)", out)
    if not m or m.group(1) == "None":
        sys.exit("no Kaggle credentials: save the API token to ~/.kaggle/access_token")
    return m.group(1)


def cmd_upload(args):
    user = username()
    folder = WORK / "kaggle_dataset"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    pack = [sys.executable, str(ROOT / "freerun" / "pack_for_kaggle.py"),
            "--output", str(folder / "coding_tutor_bundle.zip")]
    if args.tasks_dir:
        pack += ["--tasks-dir", args.tasks_dir]
    if args.out_dir:
        pack += ["--out-dir", args.out_dir]
    if args.include_output:
        pack += ["--include-output", args.include_output]
    subprocess.run(pack, check=True)
    ref = f"{user}/{DATASET_SLUG}"
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET_SLUG, "id": ref, "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")
    exists = kaggle("datasets", "status", ref, check=False, capture=True).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", folder, "-m", args.message)
    else:
        kaggle("datasets", "create", "-p", folder)  # private by default
    print(f"dataset {ref} {'updated' if exists else 'created'} (private)")


def set_config(nb, assignments):
    """Replace `NAME = ...` lines (keeping their comment) in the notebook's code cells."""
    for a in assignments:
        name, _, value = a.partition("=")
        name, value = name.strip(), value.strip()
        pat = re.compile(r"^(%s\s*=\s*)(.*?)(\s+#.*)?$" % re.escape(name))
        hits = 0
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            lines = "".join(cell["source"]).split("\n")
            for i, line in enumerate(lines):
                m = pat.match(line)
                if m:
                    lines[i] = f"{m.group(1)}{value}{m.group(3) or ''}"
                    hits += 1
            cell["source"] = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
        if hits != 1:
            sys.exit(f"--set {name}: found {hits} lines `{name} = ...` in the notebook (need exactly 1)")


def cmd_push(args):
    user = username()
    src = Path(args.notebook)
    slug = args.slug or SLUGS.get(src.name) or src.stem.replace("_", "-")
    folder = WORK / f"kernel_{slug}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    nb = json.loads(src.read_text(encoding="utf-8"))
    set_config(nb, args.set or [])
    (folder / src.name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    sources = list(args.input_kernel or [])
    if args.resume:
        sources.append(f"{user}/{slug}")
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": src.name, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/{DATASET_SLUG}"], "kernel_sources": sources,
            "competition_sources": [], "model_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    kaggle("kernels", "push", "-p", folder, "--accelerator", args.accelerator)
    print(f"pushed {user}/{slug}; follow it with: python freerun/kaggle_run.py status {slug}")


def ref_of(slug):
    return slug if "/" in slug else f"{username()}/{slug}"


def cmd_status(args):
    kaggle("kernels", "status", ref_of(args.slug))


def cmd_logs(args):
    kaggle("kernels", "logs", ref_of(args.slug), check=False)


def cmd_output(args):
    """Download results.zip and the run log (retried: the download host sometimes times out) and unzip."""
    dst = Path(args.dir or ROOT / "kaggle_output" / args.slug.split("/")[-1])
    dst.mkdir(parents=True, exist_ok=True)
    ref = ref_of(args.slug)
    (dst / "results.zip").unlink(missing_ok=True)  # do not mistake an older download for this one
    for attempt in range(1, 4):
        kaggle("kernels", "output", ref, "-p", dst, "-o", "--file-pattern", args.pattern, check=False)
        if (dst / "results.zip").exists():
            break
        print(f"download attempt {attempt} incomplete, retrying")
    zip_path = dst / "results.zip"
    if not zip_path.exists():
        sys.exit(f"results.zip was not downloaded to {dst}")
    out = dst / "output"
    if out.exists():
        shutil.rmtree(out)
    shutil.unpack_archive(zip_path, out)
    print(f"downloaded and unpacked to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("upload", help="pack code + tasks and create/update the private dataset")
    p.add_argument("--tasks-dir")
    p.add_argument("--out-dir")
    p.add_argument("-m", "--message", default="update tasks and code")
    p.add_argument("--include-output", help="earlier results (e.g. kaggle_output/<slug>/output) to continue from")
    p.set_defaults(func=cmd_upload)
    p = sub.add_parser("push", help="run a notebook on Kaggle as a new version")
    p.add_argument("notebook")
    p.add_argument("--set", action="append", metavar="NAME=VALUE", help="override a CONFIG line (Python value)")
    p.add_argument("--slug", help="notebook name on Kaggle")
    p.add_argument("--resume", action="store_true", help="add this notebook's previous output as an input")
    p.add_argument("--input-kernel", action="append", help="another notebook whose output to add (owner/slug)")
    p.add_argument("--accelerator", default="NvidiaTeslaT4", help="NvidiaTeslaT4 = GPU T4 x2")
    p.set_defaults(func=cmd_push)
    for name, func in (("status", cmd_status), ("logs", cmd_logs)):
        p = sub.add_parser(name)
        p.add_argument("slug")
        p.set_defaults(func=func)
    p = sub.add_parser("output", help="download a notebook's results.zip + log and unpack it")
    p.add_argument("slug")
    p.add_argument("--dir")
    p.add_argument("--pattern", default=r"results\.zip|.*\.log", help="regex of the output files to download")
    p.set_defaults(func=cmd_output)
    p = sub.add_parser("quota", help="weekly GPU hours used / left")
    p.set_defaults(func=lambda a: kaggle("quota"))
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
