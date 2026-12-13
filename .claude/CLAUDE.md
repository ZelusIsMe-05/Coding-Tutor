# Coding-Tutor, Nhóm 7: rules for Claude

This is a fork of TRAVER/DICT (paper: `2025.findings-acl.642.pdf`). The group rebuilds the data with its own synthetic NLP coding tasks on free or cheap GPUs. The group lead agreed these rules, so follow them. If a request conflicts with one, say so and ask before acting. Reply in the user's language (Vietnamese).

## Pipeline
1. `datagen/`: Claude Code generates tasks from `datagen/seeds.jsonl` into `datagen/tasks/<id>/` (the master copies). A task counts only if `python datagen/validate.py check <id>` prints PASS.
2. `python freerun/make_split.py build` copies the passed tasks and their results into `dataset/<domain>/{train,test}/`.
3. `freerun/colab/colab_1_dialogue_posttest.ipynb`: vanilla dialogues (the tutor teaches the student, 3 levels), then a post-test. Merge the downloaded zip with `python freerun/merge_results.py <zip>` into `output_gen/`.
4. `freerun/colab/colab_2_train_verifier.ipynb`: verifier data (`freerun/build_verifier_data.py --design`), training, then AUC (`freerun/eval_verifier.py`).
5. Not done yet: TRAVER runs (`traver/run_traver.py`) and the final evaluation.

Details are in `datagen/README.md`, `dataset/README.md` and `freerun/README.md`.

## Fixed decisions (change only with the lead)
- **Task ids:** plain numbers `001`–`200` everywhere. Never add prefixes such as `o1_`. Seeds `o2_`…`o4_` are unused.
- **Task set:** 10 domains × (10 train + 10 test) = 200 tasks.
- **`dataset/manifest.csv`** (task_id, domain, split, fold) is append-only. Never change the split or fold of a task already listed.
- **Two evaluation designs**, on the same tasks and the same vanilla dialogues:
  - `ours`: 1 verifier trained on the train split. Vanilla vs TRAVER on the 100 test tasks.
  - `cv5` (the paper's scheme): fold = position inside its (domain, split) group, mod 5, so each fold has 40 tasks. Verifier k is trained on the other 4 folds, and TRAVER runs on fold k.
- **Sampling rules:**
  - Never train the `ours` verifier on test-split data.
  - Split by task, never by utterance.
  - Balance the labels inside each training set.
  - Take the last checkpoint, never the best one on held-out data.
  - Use held-out samples only to report AUC.
- **Labels** are automatic (`traver/verifier/data_utils.py`):
  - In the post-test the student writes the code 10 times (temperature 0.4). The dialogue passes if any attempt passes all unit tests.
  - Tutor turn t of T gets t/T if the dialogue passed, else 0.
  - 1 sample = 1 tutor utterance (the teacher approved this count).
- **Models:**
  - The student is `llama3.1:8b`, fixed in every experiment.
  - The verifier base is `mistralai/Mistral-7B-v0.1` (4-bit + LoRA): one verifier, shared by all tutors.
  - The vanilla training data comes from the tutor `qwen2.5:7b-instruct`.
  - The teacher requires tutors from **different model families**, not versions of one family. Llama cannot be a tutor, since it is the student.
- **Open, ask the lead:**
  - LR 1e-5 (paper) or 1e-4;
  - manual label overrides;
  - whether cv5 runs only for Qwen;
  - which other tutor families to use.

## Generating tasks (left, all train: 157–162, 167–170, 175–178, 183–188, 197–200)
- `run_gen.py` starts `claude -p --model claude-opus-5-5 --effort xhigh` sessions, 4 tasks each, about 15 min per session. It needs a logged-in Claude Code.
- Each member generates their **own** ids, so two machines never take the same seed: `python datagen/run_gen.py --task-ids 145 146 147 148`.
  - `--dry-run` shows the plan.
  - `--max-batches N` or `--stop-at "YYYY-MM-DD HH:MM"` bound the run.
  - The file `datagen/state/STOP` stops it before the next session.
  - At a usage limit the run waits for the reset. With `--max-consecutive-errors 1` it stops instead.
- If a run was killed, delete every `datagen/tasks/<id>/` that has no `_validation.json` before running again.
- Never edit `datagen/seeds.jsonl` or rerun `make_seeds.py` / `add_seeds.py`. Fix a failing task by improving it, never by weakening its tests.
- Afterwards run:
  1. `python datagen/validate.py check-all`
  2. `python freerun/make_split.py build`
  3. `python freerun/make_split.py status`

  Then commit `datagen/tasks/` and `dataset/`.

## Working rules
- Start long or quota-using runs (task generation, Colab or Kaggle) only when the user asks. Bound them, and say how to stop them.
- Back up `output_gen/` before merging new results. Merge only with `freerun/merge_results.py`.
- Never read, print or commit secrets (Kaggle/HF/GitHub tokens, `.env`, `.claude/settings.local.json`).
- `output/` (the authors' results) and `bundles/` stay local.
- Commit or push only when asked.
