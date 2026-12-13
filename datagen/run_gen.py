#!/usr/bin/env python3
"""Generate tasks automatically with Claude Code in headless mode (`claude -p`).

Each batch is a fresh Claude Code session that reads GEN_SPEC.md and the worked
example, writes a few tasks, and runs the validator on each until it passes.
After the batch, this script validates again, asks Claude once to repair any
failing task, and moves on. Progress is stored on disk, so you can stop with
Ctrl+C and run the same command again to continue.

Usage (from the Coding-Tutor folder):
  python datagen/run_gen.py --owner 1 --max-batches 1    # trial: one batch of 4 tasks
  python datagen/run_gen.py --owner 1                    # all pending seeds of owner 1
  python datagen/run_gen.py --task-ids 145 146           # specific seeds
  python datagen/run_gen.py --owner 1 --dry-run          # print the prompt and command only
"""

import argparse
import csv
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
TASKS_DIR = HERE / "tasks"
SEEDS_FILE = HERE / "seeds.jsonl"
STATE_DIR = HERE / "state"
LOG_DIR = HERE / "logs"
ATTEMPTS_FILE = STATE_DIR / "attempts.json"
RUN_LOG = STATE_DIR / "run_log.csv"
STOP_FILE = STATE_DIR / "STOP"  # create this file to stop before the next Claude session

ALLOWED_TOOLS = [
    "Read", "Write", "Edit", "Glob", "Grep",
    "Bash(python datagen/validate.py *)",
    "PowerShell(python datagen/validate.py *)",
]


# --------------------------------------------------------------------------- small utilities

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_seeds():
    if not SEEDS_FILE.exists():
        sys.exit("datagen/seeds.jsonl not found. Run:  python datagen/make_seeds.py")
    return [json.loads(l) for l in SEEDS_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]


def find_claude(explicit):
    if explicit:
        return explicit
    for name in ("claude", "claude.exe", "claude.cmd"):
        found = shutil.which(name)
        if found:
            return found
    candidates = []
    for root in (".vscode/extensions", ".vscode-insiders/extensions", ".cursor/extensions"):
        base = Path.home() / root
        if base.is_dir():
            for ext in base.glob("anthropic.claude-code-*"):
                for exe in ("resources/native-binary/claude.exe", "resources/native-binary/claude"):
                    if (ext / exe).exists():
                        candidates.append(ext / exe)
    if candidates:
        return str(max(candidates, key=lambda p: p.stat().st_mtime))
    return None


RESET_RE = re.compile(r"resets\s+(?:([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+(?:at\s+)?)?"
                      r"(\d{1,2})(?::(\d{2}))?\s*([ap]m)", re.I)
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def parse_reset(message, now_dt=None):
    """'... resets 1:50pm (Asia/Ho_Chi_Minh)' -> local datetime of that reset, or None."""
    m = RESET_RE.search(message or "")
    if not m:
        return None
    mon, day, hour, minute, ampm = m.groups()
    hour = int(hour) % 12 + (12 if ampm.lower() == "pm" else 0)
    now_dt = now_dt or datetime.datetime.now()
    try:
        t = now_dt.replace(hour=hour, minute=int(minute or 0), second=0, microsecond=0)
        if mon and mon[:3].lower() in MONTHS:
            t = t.replace(month=MONTHS.index(mon[:3].lower()) + 1, day=int(day))
            if t < now_dt - datetime.timedelta(days=1):
                t = t.replace(year=t.year + 1)
        elif t <= now_dt - datetime.timedelta(minutes=1):
            t += datetime.timedelta(days=1)
    except ValueError:
        return None
    return t


def sleep_until(wake):
    while True:  # short naps, so a laptop sleep or clock change does not oversleep
        left = (wake - datetime.datetime.now()).total_seconds()
        if left <= 0 or STOP_FILE.exists():
            return
        time.sleep(min(left, 60))


def wait_after_error(args, res, stop_at):
    """Sleep after a CLI error (until the usage-limit reset when the message names one).
    Returns False when the run should stop instead."""
    reset = parse_reset(res["message"])
    if reset:
        wake = reset + datetime.timedelta(minutes=args.reset_margin_min)
        why = f"usage limit, resets {reset:%Y-%m-%d %H:%M}"
    else:
        wake = datetime.datetime.now() + datetime.timedelta(minutes=args.wait_on_error_min)
        why = "error"
    if stop_at and wake >= stop_at:
        print(f"[{now()}] {why}; waking at {wake:%Y-%m-%d %H:%M} would pass --stop-at "
              f"{stop_at:%Y-%m-%d %H:%M}, stopping.", flush=True)
        return False
    print(f"[{now()}] {why}; sleeping until {wake:%Y-%m-%d %H:%M} ...", flush=True)
    sleep_until(wake)
    return not STOP_FILE.exists()


def task_status(task_id):
    tdir = TASKS_DIR / task_id
    if not (tdir / "meta.json").exists():
        return "missing"
    v = load_json(tdir / "_validation.json", None)
    return v["status"] if v else "unchecked"


def used_names(seeds_by_id, domains):
    packages, functions = set(), set()
    if TASKS_DIR.exists():
        for meta_path in TASKS_DIR.glob("*/meta.json"):
            meta = load_json(meta_path, {})
            comp = str(meta.get("completion_path", ""))
            if comp:
                packages.add(comp.replace("\\", "/").split("/")[0])
            seed = seeds_by_id.get(meta_path.parent.name, {})
            if meta.get("function_name") and seed.get("domain") in domains:
                functions.add(meta["function_name"])
    packages.add("textkit")  # used by the worked example
    return sorted(packages), sorted(functions)


# --------------------------------------------------------------------------- prompts

def generation_prompt(batch, packages, functions):
    seeds = "\n".join(json.dumps(s, ensure_ascii=False) for s in batch)
    ids = ", ".join(s["task_id"] for s in batch)
    return f"""Generate {len(batch)} synthetic coding-tutoring tasks for a research dataset.

First read datagen/GEN_SPEC.md completely and follow it exactly. Then read every file of the worked example in datagen/examples/example_001/ to see the expected quality and format. Do not copy its domain, names or structure.

Seeds, one JSON object per task. Honor every field:
{seeds}

Top-level package names already used by other tasks (choose a new, different one for every task): {", ".join(packages) or "none"}
Target function names already used in these domains (do not reuse them or close variants): {", ".join(functions) or "none"}

Work through the tasks one at a time. For each task:
1. Write all files under datagen/tasks/<task_id>/ following the layout in the spec.
2. Run `python datagen/validate.py check <task_id>` and fix the task until it prints PASS. Fix problems by improving the task, never by weakening the tests, declaring unused dependencies, or writing a deliberately broken naive_solution.

Only create or edit files inside datagen/tasks/<task_id>/ for these task ids: {ids}. Do not modify any other file.
When you are done, reply with one line per task: <task_id> PASS, or <task_id> FAIL and the reason.
"""


def repair_prompt(failures):
    parts = []
    for tid, errors in failures.items():
        parts.append(f"## {tid}\n" + "\n".join(f"- {e}" for e in errors))
    ids = ", ".join(failures)
    return f"""Some generated coding-tutoring tasks failed validation. Read datagen/GEN_SPEC.md first, then look at each failing task under datagen/tasks/<task_id>/ and fix it in place.

Validator errors:

{chr(10).join(parts)}

For each task, fix the files and run `python datagen/validate.py check <task_id>` until it prints PASS. Fix problems by improving the task, never by weakening the tests, declaring unused dependencies, or writing a deliberately broken naive_solution. If the design cannot work, redesign the task while keeping its seed (datagen/seeds.jsonl).

Only edit files inside datagen/tasks/<task_id>/ for these task ids: {ids}.
When you are done, reply with one line per task: <task_id> PASS, or <task_id> FAIL and the reason.
"""


# --------------------------------------------------------------------------- running claude

def run_claude(args, claude, prompt, label):
    cmd = [claude, "-p", "--model", args.model, "--effort", args.effort,
           "--permission-mode", "acceptEdits", "--allowedTools", *ALLOWED_TOOLS,
           "--output-format", "json", "--no-session-persistence"]
    if args.max_budget_usd:
        cmd += ["--max-budget-usd", str(args.max_budget_usd)]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_base = LOG_DIR / f"{stamp}_{label}"
    log_base.with_suffix(".prompt.txt").write_text(prompt, encoding="utf-8")

    env = dict(os.environ)
    for key in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SSE_PORT"):
        env.pop(key, None)  # allow running from a terminal inside a Claude Code session
    env["CAVEMAN_DEFAULT_MODE"] = "off"  # keep the caveman plugin's terse-style hook out of generation sessions
    started = time.time()
    timed_out = False
    try:
        proc = subprocess.run(cmd, input=prompt, cwd=PROJECT, env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=args.timeout_min * 60)
        stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        timed_out = True
        stdout = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        rc = -1
    duration = time.time() - started
    log_base.with_suffix(".out.json").write_text(stdout, encoding="utf-8")
    if stderr.strip():
        log_base.with_suffix(".err.txt").write_text(stderr, encoding="utf-8")

    info = {}
    try:
        parsed = json.loads(stdout)
        if isinstance(parsed, list):
            parsed = next((x for x in reversed(parsed) if isinstance(x, dict) and x.get("type") == "result"), {})
        info = parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass
    is_error = timed_out or rc != 0 or bool(info.get("is_error"))
    message = str(info.get("result") or stderr or stdout).strip()
    return {
        "rc": rc, "timed_out": timed_out, "is_error": is_error, "duration_s": round(duration),
        "cost_usd": info.get("total_cost_usd"), "turns": info.get("num_turns"),
        "message": message[-1500:], "log": str(log_base),
    }


def validate(task_ids):
    existing = [t for t in task_ids if (TASKS_DIR / t / "meta.json").exists()]
    if existing:
        subprocess.run([sys.executable, str(HERE / "validate.py"), "check", *existing], cwd=PROJECT)
    results = {}
    for t in task_ids:
        v = load_json(TASKS_DIR / t / "_validation.json", None) if t in existing else None
        results[t] = v if v else {"status": "missing", "errors": ["no meta.json was written"]}
    return results


def append_run_log(row):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    new = not RUN_LOG.exists()
    with open(RUN_LOG, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


# --------------------------------------------------------------------------- main loop

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--owner", type=int, help="generate the pending seeds of this owner (1-4)")
    who.add_argument("--task-ids", nargs="+", help="generate these seeds (task ids)")
    ap.add_argument("--batch-size", type=int, default=4, help="tasks per Claude session (default 4)")
    ap.add_argument("--max-batches", type=int, default=0, help="stop after this many batches (0 = no limit)")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="xhigh", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--claude", help="path to the claude executable (found automatically if omitted)")
    ap.add_argument("--timeout-min", type=int, default=60, help="time limit per Claude session")
    ap.add_argument("--max-attempts", type=int, default=2, help="generation attempts per seed")
    ap.add_argument("--no-repair", action="store_true", help="skip the automatic repair session")
    ap.add_argument("--wait-on-error-min", type=int, default=20,
                    help="wait before retrying after a CLI error whose message names no reset time")
    ap.add_argument("--reset-margin-min", type=int, default=3,
                    help="after a usage limit, sleep until the reset time named in the error plus this margin")
    ap.add_argument("--stop-at", help='local time "YYYY-MM-DD HH:MM": start no Claude session after it, '
                                      'and stop instead of waiting past it')
    ap.add_argument("--max-consecutive-errors", type=int, default=6)
    ap.add_argument("--max-budget-usd", type=float, help="per-session spending cap (API billing only)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    seeds = load_seeds()
    seeds_by_id = {s["task_id"]: s for s in seeds}
    if args.task_ids:
        unknown = [t for t in args.task_ids if t not in seeds_by_id]
        if unknown:
            sys.exit(f"unknown task ids: {unknown}")
        selected = [seeds_by_id[t] for t in args.task_ids]
    else:
        selected = [s for s in seeds if s["owner"] == args.owner]
        if not selected:
            sys.exit(f"no seeds for owner {args.owner}")

    claude = find_claude(args.claude)
    if not claude and not args.dry_run:
        sys.exit("claude executable not found. Pass --claude <path to claude.exe>.")
    check = subprocess.run([sys.executable, "-m", "pytest", "--version"], capture_output=True)
    if check.returncode != 0 and not args.dry_run:
        sys.exit("pytest is missing. Run:  python -m pip install pytest")

    stop_at = datetime.datetime.strptime(args.stop_at, "%Y-%m-%d %H:%M") if args.stop_at else None
    if STOP_FILE.exists() and not args.dry_run:
        STOP_FILE.unlink()  # a leftover from an earlier run
    attempts = load_json(ATTEMPTS_FILE, {})
    batches_done, consecutive_errors = 0, 0
    leftover = {}  # task id -> errors: failing tasks whose batch or repair was cut off by a CLI error
    print(f"[{now()}] claude: {claude}\n[{now()}] model {args.model}, effort {args.effort}, "
          f"batch size {args.batch_size}" + (f", stop at {stop_at:%Y-%m-%d %H:%M}" if stop_at else ""),
          flush=True)
    try:
        while True:
            if STOP_FILE.exists():
                print(f"[{now()}] found {STOP_FILE}, stopping.")
                break
            if stop_at and datetime.datetime.now() >= stop_at:
                print(f"[{now()}] reached --stop-at {stop_at:%Y-%m-%d %H:%M}.")
                break
            if leftover and not args.no_repair and not args.dry_run:
                print(f"[{now()}] repairing {', '.join(leftover)} (cut off earlier) ...", flush=True)
                rep = run_claude(args, claude, repair_prompt(leftover), f"repair_{next(iter(leftover))}")
                fixed = validate(list(leftover))
                leftover = {t: r["errors"] for t, r in fixed.items() if r["status"] == "fail"}
                summary = " ".join(f"{t}:{r['status']}" for t, r in fixed.items())
                append_run_log({"time": now(), "task_ids": " ".join(fixed), "rc": rep["rc"],
                                "timed_out": rep["timed_out"], "cost_usd": rep["cost_usd"], "turns": rep["turns"],
                                "duration_s": rep["duration_s"], "results": summary, "repair": "leftover repair",
                                "log": rep["log"]})
                if rep["is_error"] and not rep["timed_out"]:
                    consecutive_errors += 1
                    print(f"[{now()}] Claude returned an error (rc={rep['rc']}): {rep['message'][:400]}")
                    if consecutive_errors >= args.max_consecutive_errors or not wait_after_error(args, rep, stop_at):
                        break
                    continue
                consecutive_errors = 0
                leftover = {}  # one repair try, as for a normal batch
                print(f"[{now()}] leftover repair done: {summary}", flush=True)
                continue
            pending = [s for s in selected
                       if task_status(s["task_id"]) == "missing" and attempts.get(s["task_id"], 0) < args.max_attempts]
            if not pending:
                print(f"[{now()}] nothing left to generate.")
                break
            if args.max_batches and batches_done >= args.max_batches:
                print(f"[{now()}] reached --max-batches {args.max_batches}.")
                break
            batch = pending[:args.batch_size]
            ids = [s["task_id"] for s in batch]
            packages, functions = used_names(seeds_by_id, {s["domain"] for s in batch})
            prompt = generation_prompt(batch, packages, functions)
            if args.dry_run:
                print("command:", claude or "claude", "-p --model", args.model, "--effort", args.effort,
                      "--permission-mode acceptEdits --allowedTools", " ".join(f'"{t}"' for t in ALLOWED_TOOLS),
                      "--output-format json --no-session-persistence   (prompt on stdin)\n")
                print(prompt)
                break

            for t in ids:
                attempts[t] = attempts.get(t, 0) + 1
            save_json(ATTEMPTS_FILE, attempts)
            print(f"[{now()}] batch {batches_done + 1}: generating {', '.join(ids)} ...", flush=True)
            res = run_claude(args, claude, prompt, f"gen_{ids[0]}")
            results = validate(ids)

            if res["is_error"] and not res["timed_out"]:
                for t in ids:  # a CLI error (e.g. usage limit) should not use up attempts
                    if results[t]["status"] == "missing":
                        attempts[t] -= 1
                save_json(ATTEMPTS_FILE, attempts)
                leftover.update({t: r["errors"] for t, r in results.items() if r["status"] == "fail"})
                consecutive_errors += 1
                print(f"[{now()}] Claude returned an error (rc={res['rc']}): {res['message'][:400]}")
                print(f"[{now()}] batch status: " + " ".join(f"{t}:{r['status']}" for t, r in results.items()),
                      flush=True)
                if consecutive_errors >= args.max_consecutive_errors:
                    print(f"[{now()}] {consecutive_errors} errors in a row, stopping. See {res['log']}.*")
                    break
                if not wait_after_error(args, res, stop_at):
                    break
                continue
            consecutive_errors = 0

            repaired = ""
            failures = {t: r["errors"] for t, r in results.items() if r["status"] == "fail"}
            if failures and not args.no_repair:
                print(f"[{now()}] repairing {', '.join(failures)} ...", flush=True)
                rep = run_claude(args, claude, repair_prompt(failures), f"repair_{next(iter(failures))}")
                results.update(validate(list(failures)))
                repaired = f"repair rc={rep['rc']} cost={rep['cost_usd']}"
                if rep["is_error"] and not rep["timed_out"]:  # e.g. the usage limit hit during the repair
                    leftover.update({t: r["errors"] for t, r in results.items() if r["status"] == "fail"})
                    print(f"[{now()}] repair returned an error (rc={rep['rc']}): {rep['message'][:400]}")
                    if leftover and not wait_after_error(args, rep, stop_at):
                        batches_done += 1
                        append_run_log({"time": now(), "task_ids": " ".join(ids), "rc": res["rc"],
                                        "timed_out": res["timed_out"], "cost_usd": res["cost_usd"],
                                        "turns": res["turns"], "duration_s": res["duration_s"],
                                        "results": " ".join(f"{t}:{results[t]['status']}" for t in ids),
                                        "repair": repaired, "log": res["log"]})
                        break

            batches_done += 1
            summary = " ".join(f"{t}:{results[t]['status']}" for t in ids)
            print(f"[{now()}] batch {batches_done} done in {res['duration_s'] // 60} min: {summary}", flush=True)
            append_run_log({"time": now(), "task_ids": " ".join(ids), "rc": res["rc"],
                            "timed_out": res["timed_out"], "cost_usd": res["cost_usd"], "turns": res["turns"],
                            "duration_s": res["duration_s"], "results": summary, "repair": repaired,
                            "log": res["log"]})
    except KeyboardInterrupt:
        print(f"\n[{now()}] interrupted. Run the same command again to continue.")

    counts = {}
    for s in selected:
        st = task_status(s["task_id"])
        if st == "missing" and attempts.get(s["task_id"], 0) >= args.max_attempts:
            st = "gave_up"
        counts[st] = counts.get(st, 0) + 1
    print(f"[{now()}] status of the selected seeds: " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
