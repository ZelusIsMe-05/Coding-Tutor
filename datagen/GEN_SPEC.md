# Generation spec: synthetic repository-level coding tasks

You are writing tasks for a coding-tutoring dataset modeled on EvoCodeBench as used by the TRAVER / DICT paper. Each task is a small, realistic Python project ("mini-repo") with one **target function**. Later, an LLM tutor will guide simulated students through implementing the target, and the students' code will be graded by the tests you write. Your output is the task only: no dialogues, no labels.

Read this whole file, then every file in `datagen/examples/example_001/`, before writing anything. The example shows the expected quality. Do not reuse its domain, names, or structure.

## How the task is used (why the rules exist)

| Who | Sees |
|---|---|
| Tutor | target signature and docstring, code above the target, **all** dependencies (namespace plus signature and docstring), reference solution steps |
| Low-level student | target signature and docstring only |
| Medium-level student | the above plus about half of the dependencies |
| High-level student | the above plus the code above the target |

So:
- A student who sees only the signature and docstring must **not** be able to pass the tests. Passing must require knowing the repository: which helpers exist, what they do exactly, which attribute holds what, which constant or exception to use.
- A student who knows all dependencies and follows the steps must be able to pass.
- The tests are the ground truth for pass/fail, so they must be correct, deterministic, and test the target's behavior.

## Input: the seed

Each task comes with a seed object. Honor every field:
- `domain`, `domain_description`: what the project is about.
- `kind`: `method` (the target is a method of a class) or `function` (a module-level function).
- `dependencies`: how many dependencies of each type the target must use (see definitions below). Being off by one is acceptable when the design really needs it. Never use zero.
- `solution_steps`: number of reference steps (5-10).
- `python_feature`: a Python feature that the target or its module should use naturally.
- `knowledge_trap`: the kind of repository knowledge that makes the task impossible to guess. Interpret it in a way that fits the domain.
- `context_size` / `context_hint`: approximate length of the module that contains the target.

## Output layout

```
datagen/tasks/<task_id>/
  meta.json
  repo/
    <package>/__init__.py
    <package>/<module>.py          # contains the target, fully implemented
    <package>/<other_module>.py    # holds the cross-file dependencies (one or more files)
    tests/test_<something>.py      # pytest tests for the target
```

- `<package>` is a short, realistic, lower-case package name that is unique across all tasks (you will be given the names already used). Do not name it after the domain verbatim; invent a project name such as `slotwise`, `ledgerly`, `morphkit`.
- Tests import from the package (`from slotwise.calendar import Booking`). The validator runs `python -m pytest tests` from inside `repo/`.
- Do not add `conftest.py`, `setup.py` or `pyproject.toml`.

## Repository code rules

- Python 3.10, **standard library only**. No network, no subprocess, no threads, no randomness without a fixed seed, no reading the clock in code paths the tests exercise. Pass "now" in as an argument instead.
- File I/O only inside tests, and only through pytest's `tmp_path`.
- Write it like real project code: meaningful names, type hints, short docstrings on helpers (1-3 lines, like real code), comments only where useful. The target module also contains other functions or methods around the target (the "code contexts"), sized according to `context_hint`. Put some code **after** the target too.
- The target is implemented in place, correctly. Its body is the reference solution (typically 6-30 lines).

## The target's docstring (exact format)

```python
    def name(self, arg: Type, other: Type = default) -> ReturnType:
        """
        <One paragraph: what the function does, in behavioral terms, complete enough that someone who knows the repository can implement it unambiguously. Mention edge cases the tests check (errors raised, empty input, ordering).>

        Input-Output Arguments
        :param self: ClassName. <what the instance provides>      (methods only)
        :param arg: Type. <meaning>
        :param other: Type, optional. <meaning>. Defaults to <default>.
        :return: ReturnType. <meaning>
        """
```

- Describe **what**, not **how**: never name private helpers, private attributes or constants (anything starting with `_`), and avoid naming public helpers too. Say "normalized the same way as the rest of the index", not "calls `_fold`".
- Do not leak exact constant values that the student is supposed to learn from the repository.

## Dependencies

A dependency is a repository element that the target's body uses directly:

| Type | Definition | Namespace format |
|---|---|---|
| `intra_class` | attribute or method of the target's own class (`self._x`, `self.helper()`) | `package.module.Class.member` |
| `intra_file` | function, class, constant, or another class's member defined in the target's module | `package.module.name` or `package.module.OtherClass.member` |
| `cross_file` | element defined in a different module of the package | `package.other_module.name` or `package.other_module.Class.member` |

Rules:
- Every declared dependency is used in the target body, and every repository element the target body uses is declared. The validator checks both directions. Builtins and standard-library names are not dependencies.
- Use the namespace where the element is **defined**. A cross-file function imported into the target module is still `package.other_module.func`.
- Each dependency must matter: at least one test should fail if the student does not use it or uses a plausible guess instead (for example, the normal Levenshtein distance instead of the project's keyboard-weighted one, `.lower()` instead of the project's normalizer, `ValueError` instead of the project's `QuotaExceeded`).
- Dependencies must not be trivial wrappers that do nothing; each should encode real project knowledge.
- Helpers' own docstrings should describe them accurately, because the tutor learns the project from them.

## Tests

- 4-8 pytest functions named `test_<behavior>`, in one or more `repo/tests/test_*.py` files.
- Deterministic and fast (well under a second in total). Exact expected values, computed by hand from the repository's rules. Recheck them.
- Test through the public behavior of the target. Build objects through the class's normal constructor or factory, the way a user of the project would.
- Cover the main path, the edge cases the docstring promises, and at least one case per knowledge trap.
- Never write a test that only the reference's incidental implementation details could pass (for example, asserting on a private attribute that the docstring does not mention) unless the docstring promises that effect.

## Reference solution steps

`reference_steps` is a list of `solution_steps` strings in the style of the example:
- `"1. Define a method named `x` that ..."` as step 1, then one concrete action per step, in order.
- Steps **do** name the dependencies (`self._vocab`, `fold_case`), because only the tutor sees them.
- Each step is one sentence or two, specific enough to implement from, without pasting the code.

## naive_solution

`naive_solution` is the target function as a competent student would write it after seeing **only** the signature and docstring: good-faith, idiomatic, no access to the repository, so it guesses attribute names, reimplements helpers in the obvious way, raises built-in exceptions, and so on. Write it as a complete `def` (no class wrapper), dedented. It must fail at least one test. Never sabotage it on purpose; if a good-faith attempt passes, the task is too guessable, so change the task, not the naive solution.

## meta.json

```json
{
  "task_id": "<task_id from the seed>",
  "namespace": "package.module.Class.function",
  "type": "method",
  "class_name": "Class",
  "function_name": "function",
  "completion_path": "package/module.py",
  "dependencies": {"intra_class": [...], "intra_file": [...], "cross_file": [...]},
  "reference_steps": ["1. ...", "2. ..."],
  "tests": ["tests/test_x.py::test_a", "..."],
  "naive_solution": "def function(self, ...):\n    ...\n",
  "knowledge_notes": "Why a student without repository knowledge fails, and which test catches which trap."
}
```

For `kind: function`: `"type": "function"`, `"class_name": null`, and the namespace has no class part. `completion_path` is relative to `repo/`. `tests` lists every test function.

## Self-check (required)

After writing a task, run:

```
python datagen/validate.py check <task_id>
```

Fix the task until it prints `PASS`. The validator runs the reference twice, a stub, and your naive solution against the tests, and checks dependencies, docstring, imports and layout. Fix failures by improving the task: never delete or weaken tests to make the reference pass, never make the naive solution deliberately bad, never declare dependencies the target does not use. Treat warnings as things to fix when reasonable.

## Diversity

- Follow the seed; it already spreads tasks over domains and shapes.
- Vary everything else as a real ecosystem would: naming style, class design, data structures, return types (lists, dicts, tuples, dataclasses, generators, None with side effects), argument lists, error handling.
- Do not reuse a target function name from the list you are given, and do not produce near-copies of earlier tasks.
- All identifiers, docstrings, comments and steps are in English.
