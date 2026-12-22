"""lerobot-eval on LIBERO with the language instruction replaced, and optional tracking of another task's goal.

Usage:
  python scripts/eval/eval_instructions.py --condition empty      [lerobot-eval args...]
  python scripts/eval/eval_instructions.py --condition wrongtask  [lerobot-eval args...]
  python scripts/eval/eval_instructions.py --instructions file.json [lerobot-eval args...]   # {"<task_id>": "text"}

Conditions (LIBERO-Goal task ids 0-9):
  original   the training instruction (sanity check: must match the baseline)
  empty      ""
  wrongtask  task i gets the instruction of task WRONG[i]; we additionally log whether the goal of task WRONG[i]
             (the task that was *named*) was reached at any step of the episode.

How it works: LeRobot's LiberoEnv stores the instruction in `task_description` (read by the policy every step).
We wrap LiberoEnv.__init__ to overwrite it, and LiberoEnv.step to evaluate the named task's BDDL goal
predicates in the current scene (all LIBERO-Goal tasks share one scene, so the objects exist). Simulator
workers re-import this module, so settings travel through environment variables, as in pusht-vla.

Named-goal hits are appended to $VLA_ALT_LOG as JSON lines {task_id, named_task_id, episode, step}; `episode`
is the LIBERO initial-state index, the same pairing key as in the baseline.
"""

import json
import os
import sys

# Task i -> task whose instruction it receives. Shift by one: every task gets a different, feasible goal in
# the same scene (all ten goals use objects present in every LIBERO-Goal episode).
WRONG = {i: (i + 1) % 10 for i in range(10)}

if __name__ == "__main__":
    args = sys.argv
    if "--condition" in args:
        i = args.index("--condition")
        os.environ["VLA_CONDITION"] = args[i + 1]
        del args[i : i + 2]
    if "--instructions" in args:
        i = args.index("--instructions")
        os.environ["VLA_INSTRUCTIONS"] = json.dumps(json.load(open(args[i + 1])))
        os.environ["VLA_CONDITION"] = "file"
        del args[i : i + 2]

CONDITION = os.environ.get("VLA_CONDITION", "original")
ALT_LOG = os.environ.get("VLA_ALT_LOG", "")
# step 9: VLA_TRACK_ALL=1 logs, for any condition, the first time each of the other tasks' goals is reached (what does
# the robot do instead?); same JSON lines as wrongtask, one per (episode, other task)
TRACK_ALL = os.environ.get("VLA_TRACK_ALL") == "1"

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs.bddl_utils import robosuite_parse_problem  # noqa: E402
from lerobot.sim.integrations import libero as lib  # noqa: E402

_SUITE = benchmark.get_benchmark_dict()[os.environ.get("SUITE", "libero_goal")]()  # step 8: libero_object
_ORIG = {i: _SUITE.get_task(i).language for i in range(_SUITE.n_tasks)}


def _instruction(task_id: int) -> str:
    if CONDITION == "original":
        return _ORIG[task_id]
    if CONDITION == "empty":
        return ""
    if CONDITION == "wrongtask":
        return _ORIG[WRONG[task_id]]
    if CONDITION == "file":
        return json.loads(os.environ["VLA_INSTRUCTIONS"])[str(task_id)]
    raise ValueError(f"unknown condition {CONDITION!r}")


def _goal_states(task_id: int):
    t = _SUITE.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
    return robosuite_parse_problem(bddl)["goal_state"]


_orig_init = lib.LiberoEnv.__init__
_orig_reset = lib.LiberoEnv.reset
_orig_step = lib.LiberoEnv.step


def _init(self, *a, **kw):
    _orig_init(self, *a, **kw)
    self.task_description = _instruction(self.task_id)
    self._named = WRONG[self.task_id] if CONDITION == "wrongtask" else None
    self._named_goal = _goal_states(self._named) if self._named is not None else None
    self._track = {j: _goal_states(j) for j in range(_SUITE.n_tasks) if j != self.task_id} if TRACK_ALL else {}


def _reset(self, *a, **kw):
    self._episode = self.init_state_id  # initial-state index used by this episode (before the stride is added)
    self._named_hit = False
    self._track_hit = set()
    self._t = 0
    return _orig_reset(self, *a, **kw)


def _step(self, action):
    out = _orig_step(self, action)
    self._t += 1
    if self._named_goal is not None and not self._named_hit:
        inner = self._env.env
        if all(inner._eval_predicate(s) for s in self._named_goal):
            self._named_hit = True
            if ALT_LOG:
                with open(ALT_LOG, "a") as f:
                    f.write(json.dumps({"task_id": self.task_id, "named_task_id": self._named,
                                        "episode": self._episode, "step": self._t}) + "\n")
    for j, goal in self._track.items():
        if j not in self._track_hit and all(self._env.env._eval_predicate(g) for g in goal):
            self._track_hit.add(j)
            if ALT_LOG:
                with open(ALT_LOG, "a") as f:
                    f.write(json.dumps({"task_id": self.task_id, "named_task_id": j,
                                        "episode": self._episode, "step": self._t}) + "\n")
    return out


lib.LiberoEnv.__init__ = _init
lib.LiberoEnv.reset = _reset
lib.LiberoEnv.step = _step

if __name__ == "__main__":
    print(f"[eval_instructions] condition={CONDITION}")
    print(f"[eval_instructions] suite={os.environ.get('SUITE', 'libero_goal')}")
    for i in range(10):
        try:
            print(f"[eval_instructions]   task {i}: {_instruction(i)!r}")
        except KeyError:  # instruction file covers a subset of tasks (LLM-selected sets: refused tasks left out)
            print(f"[eval_instructions]   task {i}: (not in the file, not evaluated)")
    # Step 6: code-input checkpoints (run names code*) need the code input installed before the policy is built,
    # and ordinary checkpoints must not get it (loading is non-strict, so a mismatch would fail silently).
    policy_path = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--policy.path=")), "")
    is_code = "/code" in policy_path
    if is_code != (os.environ.get("CODE_INPUT") == "1"):
        sys.exit(f"[eval_instructions] CODE_INPUT={os.environ.get('CODE_INPUT')} does not match policy {policy_path}")
    want = "mpnet-en" if "/codeen" in policy_path else "e5-base" if "/codee5" in policy_path else "labse"
    if is_code and os.environ.get("CODE_ENCODER", "labse") != want:  # same output size: a mix-up would not fail
        sys.exit(f"[eval_instructions] CODE_ENCODER={os.environ.get('CODE_ENCODER')} but policy {policy_path} needs {want}")
    want_mode = "hybrid" if "/codehyb" in policy_path else "replace"
    if is_code and os.environ.get("CODE_MODE", "replace") != want_mode:
        sys.exit(f"[eval_instructions] CODE_MODE={os.environ.get('CODE_MODE')} but policy {policy_path} needs {want_mode}")
    if is_code:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code_input"))
        import code_smolvla  # noqa: F401  (installs the code input, CODE_INPUT=1)
    from lerobot.scripts.lerobot_eval import main

    main()
