#!/usr/bin/env python3
"""Simulate tutor-student dialogues with models served behind any OpenAI-compatible endpoint
(Ollama, vLLM or llama.cpp on a free Kaggle/Colab GPU, or a free hosted API).

It builds exactly the same prompts and agents as traver/run_base.py (tutor, student at a given
level, moderator that decides when to stop) and writes the same files, with three differences:
- several dialogues run at the same time (--workers), so a local server is kept busy;
- models are plain names on an endpoint, so any model can be used for either role;
- a dialogue that fails because of a server error is not saved; running the same command
  again resumes and retries it (finished dialogues are skipped).

Output, one folder per student level (the layout the rest of the repo reads):
  <output_dir>/<tutor_setting>/<tutor_label>/<level>/simulated_dialogs.jsonl  (+ .json copy)

Example (from the Coding-Tutor folder):
  python freerun/run_dialogues.py \
      --prompt_element_file datagen/out/prompt_elements_gen.jsonl \
      --tutor_model qwen2.5:7b-instruct --student_model llama3.1:8b \
      --endpoint http://localhost:11434/v1 --workers 8
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "traver"))
os.chdir(ROOT)  # the prompt templates are opened with paths relative to the repo root

import tiktoken  # noqa: E402
from chatarena.agent import Player, Moderator  # noqa: E402
from chatarena.agent_selfrefine import SelfRefineTutor  # noqa: E402
from chatarena.agent_treeinstruct import TreeInstructTutor  # noqa: E402
from chatarena.arena import Arena, TooManyInvalidActions  # noqa: E402
from chatarena.backends import VLLMChat  # noqa: E402
from chatarena.environments.conversation import ModeratedConversation  # noqa: E402
from utils.make_prompt import prompt_moderator, prompt_student, prompt_tutor  # noqa: E402

LEVELS = ["low_level", "med_level", "high_level"]
TERMINAL_CONDITION = ("According to the dialogue history above, do you think the tutor's goal is completed? "
                      "Please answer 'yes' or 'no'.")


def label_for(model_name):
    """Folder name for a model: the last path component, with characters unsafe in paths replaced."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model_name.rstrip("/").split("/")[-1]).strip("-")


def read_jsonl(path):
    rows = []
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def make_backends(args):
    tutor = VLLMChat(vllm_api_key=args.api_key, vllm_endpoint=args.tutor_endpoint or args.endpoint,
                     model_name_or_path=args.tutor_model, temperature=args.temperature, top_p=args.top_p,
                     max_tokens=args.tutor_max_tokens, max_latest_messages=args.max_latest_messages)
    # same fixed sampling values as run_base.py, for consistent comparison between tutors
    student = VLLMChat(vllm_api_key=args.api_key, vllm_endpoint=args.student_endpoint or args.endpoint,
                       model_name_or_path=args.student_model, temperature=0.4, top_p=0.95,
                       max_tokens=args.student_max_tokens, max_latest_messages=args.max_latest_messages)
    moderator = VLLMChat(vllm_api_key=args.api_key, vllm_endpoint=args.student_endpoint or args.endpoint,
                         model_name_or_path=args.student_model, temperature=0.1, top_p=0.95,
                         max_tokens=100, max_latest_messages=-1)
    return tutor, student, moderator


def simulate_one(args, item, backends):
    tutor_backend, student_backend, moderator_backend = backends
    if args.tutor_setting == "vanilla":
        tutor = Player(name="tutor", role_desc=item["tutor_desc"], backend=tutor_backend)
    elif args.tutor_setting == "self_refine":
        tutor = SelfRefineTutor(name="tutor", role_desc=item["tutor_desc"], backend=tutor_backend, num_iter=1)
    else:
        tutor = TreeInstructTutor(name="tutor", role_desc=item["tutor_desc"], backend=tutor_backend)
    student = Player(name="student", role_desc=item["student_desc"], backend=student_backend)
    moderator = Moderator(role_desc=item["moderator_desc"], backend=moderator_backend,
                          terminal_condition=TERMINAL_CONDITION)
    env = ModeratedConversation(player_names=[tutor.name, student.name], moderator=moderator,
                                moderator_period="round")
    arena = Arena(players=[tutor, student], environment=env)
    arena.reset()
    try:
        arena.run(num_steps=args.max_interaction_round * 2)
    except TooManyInvalidActions:
        pass  # same as the CLI loop of run_base.py: stop the dialogue here
    conversation = []
    for msg in env.get_observation():
        conversation.append({"tutor": msg.content} if msg.agent_name == tutor.name else {"student": msg.content})
    return {"namespace": item["namespace"], "conversation": conversation}


def run_level(args, level, elements, tokenizer, backends):
    out_dir = Path(args.output_dir) / args.tutor_setting / args.tutor_label / level
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "simulated_dialogs.jsonl"
    done = {r["namespace"] for r in read_jsonl(out_path)}
    todo = [d for d in elements if d["namespace"] not in done]
    print(f"[{level}] {len(done)} dialogues already done, {len(todo)} to simulate -> {out_path}", flush=True)

    items = []
    for d in todo:
        items.append({
            "namespace": d["namespace"],
            "tutor_desc": prompt_tutor(d, tokenizer, setting="base", max_code_context=args.max_code_context),
            "student_desc": prompt_student(d, tokenizer, level=level, max_code_context=args.max_code_context,
                                           is_pretest=False),
            "moderator_desc": prompt_moderator(d, tokenizer, max_code_context=args.max_code_context),
        })

    lock = threading.Lock()
    failed = 0
    start = time.time()
    with open(out_path, "a", encoding="utf-8") as fw, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(simulate_one, args, it, backends): it["namespace"] for it in items}
        for i, fut in enumerate(as_completed(futures), 1):
            ns = futures[fut]
            try:
                row = fut.result()
            except Exception as e:  # server down, context too long, ...: retried on the next run
                failed += 1
                print(f"[{level}] FAILED {ns}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                if args.verbose:
                    traceback.print_exc()
                continue
            with lock:
                fw.write(json.dumps(row, ensure_ascii=False) + "\n")
                fw.flush()
            if i % 10 == 0 or i == len(items):
                rate = (time.time() - start) / i
                print(f"[{level}] {i}/{len(items)} done ({rate:.1f}s per dialogue, {failed} failed)", flush=True)

    # readable .json copy, in the order of the prompt element file
    order = {d["namespace"]: i for i, d in enumerate(elements)}
    rows = sorted(read_jsonl(out_path), key=lambda r: order.get(r["namespace"], len(order)))
    with open(out_dir / "simulated_dialogs.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=4, ensure_ascii=False)
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt_element_file", default="datagen/out/prompt_elements_gen.jsonl")
    ap.add_argument("--output_dir", default="output/dialogue")
    ap.add_argument("--tutor_setting", default="vanilla", choices=["vanilla", "self_refine", "tree_instruct"])
    ap.add_argument("--tutor_model", required=True, help="model name as the server knows it")
    ap.add_argument("--student_model", required=True, help="model name as the server knows it")
    ap.add_argument("--tutor_label", default=None, help="folder name for the tutor (default: from --tutor_model)")
    ap.add_argument("--endpoint", default="http://localhost:11434/v1", help="OpenAI-compatible base URL")
    ap.add_argument("--tutor_endpoint", default=None, help="if the tutor is on another server")
    ap.add_argument("--student_endpoint", default=None, help="if the student is on another server")
    ap.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS)
    ap.add_argument("--workers", type=int, default=8, help="dialogues simulated at the same time")
    ap.add_argument("--owners", nargs="*", type=int, default=None,
                    help="only the tasks of these owners (topics.csv), to split the work between accounts")
    ap.add_argument("--limit", type=int, default=0, help="only the first N tasks (pilot run)")
    ap.add_argument("--max_interaction_round", type=int, default=8)
    ap.add_argument("--max_latest_messages", type=int, default=8)
    ap.add_argument("--max_code_context", type=int, default=1024)
    ap.add_argument("--tutor_max_tokens", type=int, default=300)
    ap.add_argument("--student_max_tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    args.tutor_label = args.tutor_label or label_for(args.tutor_model)

    elements = read_jsonl(args.prompt_element_file)
    if args.owners:
        elements = [d for d in elements if d.get("owner") in set(args.owners)]
    if args.limit:
        elements = elements[:args.limit]
    print(f"{len(elements)} tasks | tutor {args.tutor_model} | student {args.student_model} | "
          f"setting {args.tutor_setting} | workers {args.workers}", flush=True)
    tokenizer = tiktoken.encoding_for_model("gpt-4")  # only used to cut long code contexts, as in run_base.py
    backends = make_backends(args)
    failed = sum(run_level(args, level, elements, tokenizer, backends) for level in args.levels)
    if failed:
        print(f"{failed} dialogues failed; run the same command again to retry them.", flush=True)
        sys.exit(1)
    print("all dialogues done.", flush=True)


if __name__ == "__main__":
    main()
