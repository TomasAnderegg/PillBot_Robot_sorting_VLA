"""
Real-robot evaluation of the pill-sorting policies (SO-101, SmolVLA).

Two commands, run from PowerShell (conda env lerobot_gpu):

    python eval_robot.py plan    # once: creates eval_plan.csv and the placement sheets in layouts/
    python eval_robot.py run     # at the robot: runs the trials one by one, saves eval_results.csv

"run" continues where you stopped: trials already saved in eval_results.csv are skipped.
Statistics are not computed here: eval_results.csv is the input for your own analysis.

Configurations (one change per step):
    A  full_ft        coloured bricks  no masking
    B  full_ft        coloured bricks  HSV masking
    C  full_ft        real pills       no masking
    D  full_ft        real pills       YOLO masking
    E  medoc_dagger   real pills       YOLO masking

Every configuration goes through my_rollout.py with --masking=none/hsv/yolo,
so the 5 configurations run the same code and only the masking changes.
"""

import csv
import os
import random
import subprocess
import sys
import time
from pathlib import Path

# ----------------------------------------------------------------------------------------------
# SETTINGS: check these before "plan"
# ----------------------------------------------------------------------------------------------
SEED = 2026                     # same seed = same plan
N_LAYOUTS = 9                   # 9 layouts x 4 targets = 36 trials per configuration (each training cell 3 times)
DURATION_S = 60                 # time limit of one trial (--duration of the rollout)

MY_ROLLOUT = Path(__file__).resolve().parent / "my_rollout.py"   # my_rollout.py in the same folder as this script
DISPLAY_DATA = "true"           # "false" if the Rerun window slows things down

FULL_FT = "TomasAnderegg/pill_sorting_full_ft_a100_v3_dagger60"
MEDOC = "TomasAnderegg/pill_sorting_medoc_dagger_mix_v2_model"

CONFIGS = {   # name: (model, objects, masking)
    "A": (FULL_FT, "bricks", "none"),
    "B": (FULL_FT, "bricks", "hsv"),
    "C": (FULL_FT, "pills", "none"),
    "D": (FULL_FT, "pills", "yolo"),
    "E": (MEDOC, "pills", "yolo"),
}
BRICK_LAYOUTS = 3               # bricks (A, B) only on layouts 1..3 (12 trials each); 9 = full version
BRICK_GROUP = ["A", "B"]        # bricks first, then real pills on the same cells
PILL_GROUP = ["C", "D", "E"]

ROBOT_ARGS = [
    "--strategy.type=base",
    "--robot.type=so101_follower",
    "--robot.port=COM4",
    "--robot.id=suiveur",
    "--robot.cameras={ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, fourcc: MJPG}}",
]

# Same mapping as my_rollout.py and pill_masking.py
PILL_TO_COLOUR = {"amox": "red", "cal": "blue", "nast": "yellow", "ibu": "green"}
PILLS = ["amox", "cal", "nast", "ibu"]                     # red, blue, yellow, green
# Only the 12 TRAINING cells (report's Appendix): 3 compartments per colour.
# The 4 held-out cells (red-square, blue-cross, yellow-circle, green-triangle) are never used here.
TRAIN_COMPARTMENTS = {
    "amox": ["circle", "cross", "triangle"],     # red
    "cal":  ["circle", "triangle", "square"],    # blue
    "nast": ["cross", "triangle", "square"],     # yellow
    "ibu":  ["circle", "cross", "square"],       # green
}

GRID = 4                        # 4 x 4 grid of 5 cm cells on the 20 x 20 cm pick area
ROWS, COLS = "ABCD", "1234"     # cell names: A1 ... D4
# Cells covered (even partly) by the pill organizer: pills are never placed there. FILL THIS IN.
ORGANIZER_CELLS = {"A1", "A2", "A3", "A4"}        # e.g. {"A1", "A2", "A3"}

HERE = Path(__file__).resolve().parent
PLAN_CSV = HERE / "eval_plan.csv"
RESULTS_CSV = HERE / "eval_results.csv"
LAYOUT_DIR = HERE / "layouts"

PLAN_FIELDS = ["trial_id", "layout_id", "objects", "config", "model", "masking",
               "target_pill", "target_colour", "compartment", "task", "vla_prompt"]
RESULT_FIELDS = PLAN_FIELDS + ["located", "grasped", "placed", "placed_is_target", "timeout",
                               "stopped_early", "valid", "return_code", "wall_time_s", "timestamp", "notes"]


# ----------------------------------------------------------------------------------------------
# PLAN
# ----------------------------------------------------------------------------------------------
def cell_name(r, c):
    return f"{ROWS[r]}{COLS[c]}"


def far_enough(cells, rule):
    """rule "corner": no two pills in touching cells, not even by a corner.
       rule "side":   no two pills in cells sharing a side (diagonal neighbours allowed).
       rule "none":   any 4 different cells (only when the organizer leaves too few free cells)."""
    for i, a in enumerate(cells):
        for b in cells[i + 1:]:
            dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
            if rule == "corner" and max(dr, dc) < 2:
                return False
            if rule == "side" and dr + dc < 2:
                return False
    return True


def random_layout(rng, rule):
    """4 different free cells (not under the organizer), spaced according to the rule."""
    free = [(r, c) for r in range(GRID) for c in range(GRID) if cell_name(r, c) not in ORGANIZER_CELLS]
    for _ in range(20000):
        cells = rng.sample(free, 4)
        if far_enough(cells, rule):
            return {pill: cell_name(*cell) for pill, cell in zip(PILLS, cells)}
    return None


def choose_rule(rng):
    """Strictest spacing that still gives varied layouts."""
    for rule in ("corner", "side", "none"):
        test = {tuple(sorted(l.values())) for l in (random_layout(random.Random(k), rule) for k in range(200)) if l}
        if len(test) >= 10:                     # at least 10 different layouts possible
            return rule
    sys.exit("Not enough free cells for 4 pills: check ORGANIZER_CELLS.")


def make_plan():
    if PLAN_CSV.exists():
        sys.exit(f"{PLAN_CSV.name} already exists. Delete it yourself if you really want a new plan.")
    rng = random.Random(SEED)
    rule = choose_rule(rng)
    print(f"Free cells: {GRID * GRID - len(ORGANIZER_CELLS)}, spacing rule: {rule}")
    rows, layouts = [], {}
    trial_id = 0
    for layout_id in range(1, N_LAYOUTS + 1):
        layouts[layout_id] = random_layout(rng, rule)
        targets = PILLS[:]
        rng.shuffle(targets)                      # order of the 4 targets in this layout

        groups = ([BRICK_GROUP] if layout_id <= BRICK_LAYOUTS else []) + [PILL_GROUP]
        for group in groups:
            shift = (layout_id - 1) % len(group)  # rotate the config order from one layout to the next
            order = group[shift:] + group[:shift]
            for config in order:
                model, objects, masking = CONFIGS[config]
                for pill in targets:
                    colour = PILL_TO_COLOUR[pill]
                    # Rotate through the pill's 3 training compartments: with 9 layouts,
                    # each of the 12 training cells is used exactly 3 times per configuration
                    compartment = TRAIN_COMPARTMENTS[pill][(layout_id - 1) % 3]
                    trial_id += 1
                    rows.append({
                        "trial_id": trial_id,
                        "layout_id": layout_id,
                        "objects": objects,
                        "config": config,
                        "model": model,
                        "masking": masking,
                        "target_pill": pill,
                        "target_colour": colour,
                        "compartment": compartment,
                        "task": f"Put the {pill} pill in the {compartment} compartment.",
                        "vla_prompt": f"Put the {colour} pill in the {compartment} compartment.",
                    })

    with open(PLAN_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PLAN_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with open(HERE / "eval_layouts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["layout_id"] + [f"{p} ({PILL_TO_COLOUR[p]})" for p in PILLS])
        for layout_id, cells in layouts.items():
            writer.writerow([layout_id] + [cells[p] for p in PILLS])

    draw_layouts(layouts)

    per_config = {c: sum(r["config"] == c for r in rows) for c in CONFIGS}
    print(f"{len(rows)} trials written to {PLAN_CSV.name} (training cells only). Trials per configuration: {per_config}")
    print(f"Placement sheets in {LAYOUT_DIR}/ and the cell list in eval_layouts.csv")


def draw_layouts(layouts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    LAYOUT_DIR.mkdir(exist_ok=True)
    face = {"red": "#dc1e1e", "blue": "#1e7ddc", "yellow": "#e6be20", "green": "#19b47d"}
    for layout_id, cells in layouts.items():
        fig, ax = plt.subplots(figsize=(5, 5.6))
        for r in range(GRID):
            for c in range(GRID):
                busy = cell_name(r, c) in ORGANIZER_CELLS
                ax.add_patch(plt.Rectangle((c, GRID - 1 - r), 1, 1, fill=busy, fc="0.85", lw=1, ec="0.6"))
                if busy:
                    ax.text(c + 0.5, GRID - 1 - r + 0.45, "organizer", ha="center", fontsize=7, color="0.4")
                ax.text(c + 0.06, GRID - 1 - r + 0.86, cell_name(r, c), fontsize=7, color="0.5")
        for pill, name in cells.items():
            r, c = ROWS.index(name[0]), COLS.index(name[1])
            colour = PILL_TO_COLOUR[pill]
            ax.add_patch(plt.Circle((c + 0.5, GRID - 1 - r + 0.45), 0.3, color=face[colour]))
            ax.text(c + 0.5, GRID - 1 - r + 0.08, f"{pill} / {colour}", ha="center", fontsize=8)
        ax.set_xlim(0, GRID)
        ax.set_ylim(0, GRID)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"Layout {layout_id}   (seen from behind the robot: row A = far side, robot below row D)", fontsize=9)
        fig.savefig(LAYOUT_DIR / f"layout_{layout_id:02d}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)


# ----------------------------------------------------------------------------------------------
# RUN
# ----------------------------------------------------------------------------------------------
def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_result(row):
    new_file = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def ask(question, choices):
    """Ask until the answer is one of the choices (single letters)."""
    while True:
        answer = input(f"{question} [{'/'.join(choices)}]: ").strip().lower()
        if answer in choices:
            return answer


def yes(question):
    return 1 if ask(question, ["y", "n"]) == "y" else 0


def rollout_command(trial):
    return [sys.executable, str(MY_ROLLOUT),
            f"--masking={trial['masking']}",
            f"--policy.path={trial['model']}",
            *ROBOT_ARGS,
            f"--task={trial['task']}",
            f"--duration={DURATION_S}",
            f"--display_data={DISPLAY_DATA}"]


def run_rollout(trial):
    """Runs one rollout. Ctrl+C = the robot has finished: stop now and go to scoring.
    Ctrl+C reaches both scripts; LeRobot then stops the robot itself, and we wait for it
    (instead of killing it) so the robot is always disconnected cleanly.
    We poll with short sleeps because on Windows a blocking wait() cannot be interrupted by Ctrl+C."""
    proc = subprocess.Popen(rollout_command(trial), cwd=MY_ROLLOUT.parent)
    stopped_early = 0
    deadline = None
    while True:
        try:
            if proc.poll() is not None:
                time.sleep(0.3)               # absorbs a Ctrl+C arriving just as the rollout ends
                return proc.returncode, stopped_early
            if deadline is not None and time.time() > deadline:
                print("The rollout did not stop by itself: killing it.")
                proc.kill()
                proc.wait()
                return proc.returncode, stopped_early
            time.sleep(0.2)
        except KeyboardInterrupt:
            if not stopped_early:
                print("\nCtrl+C: stopping the rollout, wait for the robot to stop...")
                deadline = time.time() + 20
            stopped_early = 1


def score_trial():
    """The 4 checks + who was placed. Returns a dict, or None to score again."""
    print("\nScore the trial:")
    s = {}
    s["located"] = yes("1. Located: the gripper went to the target pill first?")
    s["grasped"] = yes("2. Grasped: a pill (any pill) was lifted off the mat?")
    s["placed"] = yes("3. Placed: a pill ended entirely in the correct compartment?")
    s["placed_is_target"] = yes("   ...and that pill is the target pill?") if s["placed"] else 0
    s["timeout"] = yes("4. Timeout: the 60 s ran out before a pill was placed?")
    s["notes"] = input("Notes (optional, Enter to skip): ").strip()
    summary = ", ".join(f"{k}={v}" for k, v in s.items() if k != "notes")
    if ask(f"Save [{summary}]? (y = save, r = score again)", ["y", "r"]) == "r":
        return None
    return s


def run():
    plan = read_csv(PLAN_CSV)
    if not plan:
        sys.exit("No eval_plan.csv: run 'python eval_robot.py plan' first.")
    if not MY_ROLLOUT.exists():
        sys.exit(f"my_rollout.py not found at {MY_ROLLOUT}: fix MY_ROLLOUT at the top of this file.")

    done = {r["trial_id"] for r in read_csv(RESULTS_CSV) if r["valid"] == "1"}
    todo = [t for t in plan if t["trial_id"] not in done]
    print(f"{len(done)} trials done, {len(todo)} to go.")
    print("During a rollout: Ctrl+C = the robot has finished, skip the rest of the 60 s.\n")

    previous = None
    i = 0
    while i < len(todo):
        trial = todo[i]
        new_layout = previous is None or (trial["layout_id"], trial["objects"]) != \
            (previous["layout_id"], previous["objects"])
        print("=" * 78)
        print(f"Trial {trial['trial_id']}/{len(plan)}   layout {trial['layout_id']}   "
              f"config {trial['config']} ({trial['objects']}, masking={trial['masking']})")
        print(f"Target: {trial['target_pill']} ({trial['target_colour']}) -> {trial['compartment']}")
        print(f"VLA prompt: {trial['vla_prompt']}")
        if new_layout:
            picture = LAYOUT_DIR / f"layout_{int(trial['layout_id']):02d}.png"
            print(f"\n>>> NEW SETUP: layout {trial['layout_id']} with {trial['objects'].upper()}")
            print(f"    Picture: {picture}")
            try:
                os.startfile(picture)          # Windows: opens the picture automatically
            except (AttributeError, OSError):
                pass
        print("Check: all 4 objects on their cells, organizer empty, robot at home pose.")
        if input("Press Enter to start the rollout (q = quit): ").strip().lower() == "q":
            print("Stopped. Run again to continue from here.")
            return

        print(f"Robot running (max {DURATION_S} s). Press Ctrl+C as soon as the robot has clearly FINISHED.")
        start = time.time()
        return_code, stopped_early = run_rollout(trial)
        wall = round(time.time() - start, 1)

        if return_code != 0 and not stopped_early:
            print(f"\nThe rollout ended with an error (code {return_code}).")
            if ask("Did the robot move? (n = operator/script error: trial is repeated)", ["y", "n"]) == "n":
                append_result({**trial, "valid": 0, "return_code": return_code, "wall_time_s": wall,
                               "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "notes": "invalid: crash before the robot moved"})
                continue                          # same trial again

        scores = None
        while scores is None:
            scores = score_trial()
        append_result({**trial, **scores, "stopped_early": stopped_early, "valid": 1, "return_code": return_code,
                       "wall_time_s": wall, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        print(f"Saved trial {trial['trial_id']}.")
        print(f"Reset: put the {trial['target_pill']} back on its cell, empty the organizer.\n")
        previous = trial
        i += 1

    print("All trials done. Your results are in eval_results.csv.")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("plan", "run"):
        sys.exit("Usage: python eval_robot.py plan   |   python eval_robot.py run")
    make_plan() if sys.argv[1] == "plan" else run()
