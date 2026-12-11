#!/usr/bin/env python3
"""Unattended pipeline: as task generation (datagen/run_gen.py, running separately) produces tasks,
run the dialogue notebook on Kaggle in a few large rounds and collect everything in one folder.

For each threshold (number of finished tasks), once it is reached or task generation has stopped:
  1. snapshot the tasks that passed validation and build them (datagen/validate.py build);
  2. upload code + tasks + the dialogues collected so far as the private Kaggle dataset;
  3. run freerun/kaggle/kaggle_1_dialogue_posttest.ipynb (it skips dialogues that already exist);
  4. download the results and merge them into --collect (default output_gen/).
It exits when the last threshold is done or generation has stopped, so a background runner
can report at the end.

Example (from the Coding-Tutor folder, while run_gen.py --owner 1 runs elsewhere):
  python freerun/auto_pipeline.py --owner 1 --thresholds 50 100 --set OLLAMA_PARALLEL=6
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
RUN = [PY, str(ROOT / "freerun" / "kaggle_run.py")]


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M}] {msg}", flush=True)


def passed_tasks(owner):
    seeds = [json.loads(l) for l in (ROOT / "datagen" / "seeds.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    mine = {s["task_id"] for s in seeds if s["owner"] == owner}
    tasks = []
    for d in sorted(p for p in (ROOT / "datagen" / "tasks").iterdir() if p.name in mine):
        v = d / "_validation.json"
        try:
            if v.exists() and json.loads(v.read_text(encoding="utf-8")).get("status") == "pass":
                tasks.append(d)
        except (OSError, ValueError):
            pass  # being written right now
    return tasks


def task_namespace(task_dir):
    return json.loads((task_dir / "meta.json").read_text(encoding="utf-8"))["namespace"]


def dialogued_namespaces(collect):
    """Namespaces that already have a dialogue at every student level in the collection."""
    levels = {}
    for f in Path(collect).glob("dialogue/vanilla/*/*/simulated_dialogs.jsonl"):
        names = {json.loads(line)["namespace"] for line in open(f, encoding="utf-8") if line.strip()}
        levels.setdefault(f.parent.name, set()).update(names)
    return set.intersection(*levels.values()) if levels else set()


def generation_running():
    """Is a datagen/run_gen.py process alive? (Windows and Linux)"""
    if sys.platform == "win32":
        cmd = ["powershell", "-NoProfile", "-Command",
               "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
               "Where-Object { $_.CommandLine -like '*run_gen.py*' } | Measure-Object | "
               "Select-Object -ExpandProperty Count"]
        out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        return out.isdigit() and int(out) > 0
    out = subprocess.run(["pgrep", "-f", "run_gen.py"], capture_output=True, text=True).stdout
    return bool(out.strip())


def kaggle_exe():
    exe = shutil.which("kaggle") or str(Path(PY).parent / "Scripts" / "kaggle.exe")
    return exe


def status(ref):
    out = subprocess.run([kaggle_exe(), "kernels", "status", ref], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip().splitlines()[-1] if (out.stdout + out.stderr).strip() else ""


def dataset_ready(ref):
    out = subprocess.run([kaggle_exe(), "datasets", "status", ref], capture_output=True, text=True)
    return out.stdout.strip().endswith("ready")


def username():
    out = subprocess.run([kaggle_exe(), "config", "view"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "username:" in line:
            return line.split(":", 1)[1].strip()
    sys.exit("no Kaggle credentials")


def collect_results(src, dst):
    """The notebook started from everything collected so far (shipped in the bundle), so its output is
    a superset: copy it over the collection. verifier_data/ is replaced, being rebuilt every run."""
    shutil.rmtree(dst / "verifier_data", ignore_errors=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)


def kaggle_round(args, tasks, round_no, user):
    snap = ROOT / "freerun" / "dist" / "snapshot"
    shutil.rmtree(snap, ignore_errors=True)
    (snap / "tasks").mkdir(parents=True)
    for d in tasks:
        shutil.copytree(d, snap / "tasks" / d.name, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([PY, str(ROOT / "datagen" / "validate.py"), "build", "--tasks-dir", str(snap / "tasks"),
                    "--out-dir", str(snap / "out")], check=True)
    n_tasks = sum(1 for line in open(snap / "out" / "prompt_elements_gen.jsonl", encoding="utf-8") if line.strip())
    log(f"round {round_no}: {n_tasks} tasks built")

    upload = RUN + ["upload", "--tasks-dir", str(snap / "tasks"), "--out-dir", str(snap / "out"),
                    "-m", f"auto round {round_no}: {n_tasks} tasks"]
    collect = Path(args.collect)
    if (collect / "dialogue").is_dir():
        upload += ["--include-output", str(collect)]
    subprocess.run(upload, check=True)
    ds = f"{user}/coding-tutor-bundle"
    for _ in range(60):
        if dataset_ready(ds):
            break
        time.sleep(30)
    else:
        sys.exit("dataset did not become ready")

    push = RUN + ["push", str(ROOT / "freerun" / "kaggle" / "kaggle_1_dialogue_posttest.ipynb"), "--set", "LIMIT=0",
                  "--set", f"OWNERS=[{args.owner}]"]
    for s in args.set or []:
        push += ["--set", s]
    ref = f"{user}/{args.slug}"
    before = status(ref)  # the previous version's final status
    subprocess.run(push, check=True)
    last, seen_active, started = "", False, time.time()
    while True:
        time.sleep(60 if not seen_active else 300)
        st = status(ref)
        if st != last:
            log(f"kaggle: {st}")
            last = st
        if "RUNNING" in st or "QUEUED" in st:
            seen_active = True
            continue
        # right after a push the status can still be the previous version's: unless it changed,
        # wait (up to 30 min) to see this version start
        if not seen_active and st == before and time.time() - started < 1800:
            continue
        break
    if "COMPLETE" not in st:
        sys.exit(f"Kaggle run ended with: {st} (see https://www.kaggle.com/code/{ref})")

    dst = ROOT / "kaggle_output" / f"auto_round{round_no}"
    subprocess.run(RUN + ["output", args.slug, "--dir", str(dst)], check=True)
    collect_results(dst / "output", collect)
    log(f"round {round_no}: results merged into {collect}")
    return n_tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner", type=int, required=True)
    ap.add_argument("--thresholds", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--collect", default=str(ROOT / "output_gen"))
    ap.add_argument("--slug", default="coding-tutor-dialogue")
    ap.add_argument("--set", action="append", help="extra notebook CONFIG overrides, e.g. OLLAMA_PARALLEL=6")
    ap.add_argument("--poll-min", type=int, default=10)
    ap.add_argument("--next", type=int, default=0,
                    help="run once, now, for the next N finished tasks that have no dialogue yet "
                         "(tasks that already have dialogues are shipped too, and skipped by the notebook)")
    args = ap.parse_args()

    user = username()
    if args.next:
        done = dialogued_namespaces(args.collect)
        passed = passed_tasks(args.owner)
        old = [d for d in passed if task_namespace(d) in done]
        new = [d for d in passed if task_namespace(d) not in done][:args.next]
        log(f"{len(old)} tasks already have dialogues; running {len(new)} new ones: "
            f"{new[0].name if new else '-'} ... {new[-1].name if new else '-'}")
        if not new:
            sys.exit("no finished task without dialogues")
        kaggle_round(args, old + new, 1, user)
        log(f"finished; results in {args.collect}")
        return
    done_rounds = 0
    for i, thr in enumerate(sorted(args.thresholds), 1):
        while True:
            n = len(passed_tasks(args.owner))
            running = generation_running()
            if n >= thr or not running:
                break
            time.sleep(args.poll_min * 60)
        tasks = passed_tasks(args.owner)
        log(f"threshold {thr}: {len(tasks)} tasks passed, generation {'running' if running else 'stopped'}")
        kaggle_round(args, tasks, i, user)
        done_rounds += 1
        if not generation_running() and len(passed_tasks(args.owner)) == len(tasks):
            log("generation has stopped and every finished task has dialogues: done")
            break
    log(f"finished after {done_rounds} Kaggle round(s); results in {args.collect}")


if __name__ == "__main__":
    main()
