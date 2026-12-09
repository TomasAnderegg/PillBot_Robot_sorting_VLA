'''
Robot side: runs the plans confirmed on the phone, one pill at a time, with nothing to do in between.

phone_app.py starts this loop itself (in the background) when it runs on Windows, so pressing
"Confirm" on the phone is the last thing I do. I can also run it alone (python robot_queue.py).

For each task I launch my_rollout.py (YOLO masking + SmolVLA) as its own process with
--task="Put the amox pill in the circle compartment.", exactly as I would type it.
A new process per pill also resets the YOLO tracker (TARGET_ID in pill_masking.py), so the
target of the previous pill can't stay locked.

I assume all the pills of the plan are already in the taped area: no check, no pause.
A plan only starts if it was confirmed AFTER the robot loop started, and less than MAX_PLAN_AGE_S ago:
an old plan waiting in the queue must never make the robot move by surprise.

SHOW_RERUN opens Rerun for each pill: the front image AFTER my YOLO masking (what SmolVLA really
sees) and the joint actions. The viewer window is reused from one pill to the next.

Run (Windows, conda env lerobot_gpu), from this folder:
    python robot_queue.py          -> real robot
    python robot_queue.py --dry    -> no robot, prints the tasks: to test the phone app first
'''

import os
import subprocess
import sys
import time

import queue_files

DRY_RUN = "--dry" in sys.argv

MY_ROLLOUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pill_masking_artisanal", "my_rollout.py")
# POLICY_PATH = "TomasAnderegg/pill_sorting_medoc_dagger_mix_v1_model"   
POLICY_PATH = "TomasAnderegg/pill_sorting_medoc_dagger_mix_v2_model"
DURATION_S = 60        # one pill = one episode (~15-45 s); the rollout stops after this
MAX_PLAN_AGE_S = 60   # a plan confirmed more than 2 min ago is too old to start
SHOW_RERUN = True      # --display_data=true: Rerun viewer of what the policy sees

# Same robot arguments as record_pills_2.ps1
ROBOT_ARGS = [
    "--strategy.type=base",
    "--robot.type=so101_follower",
    "--robot.port=COM4",
    "--robot.id=suiveur",
    "--robot.disable_torque_on_disconnect=false",     # keep the torque between 2 pills so the arm does not fall
    "--robot.cameras={front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, fourcc: MJPG}}",
]

def run_task(task):
    '''One pill. Returns True if the rollout ended normally.'''
    if DRY_RUN:
        print("    [dry] would run:", task)
        time.sleep(2)
        return True
    command = [sys.executable, MY_ROLLOUT] + ROBOT_ARGS + [
        f"--policy.path={POLICY_PATH}",
        f"--task={task}",
        f"--duration={DURATION_S}",
    ]
    if SHOW_RERUN:
        command.append("--display_data=true")
    result = subprocess.run(command)
    return result.returncode == 0


def run_plan(plan):
    status = queue_files.read_status(plan["id"])
    if status is None:
        status = {"tasks": [{"task": t["task"], "state": "todo"} for t in plan["tasks"]]}
    n = len(plan["tasks"])
    print(f"\n=== plan {plan['id']}: {n} pills")

    for i, t in enumerate(plan["tasks"]):
        status["state"] = "running"
        status["message"] = f"pill {i + 1}/{n}: {t['task']}"
        status["tasks"][i]["state"] = "running"
        queue_files.write_status(plan["id"], status)
        print(f" - [{i + 1}/{n}] {t['task']}")

        ok = run_task(t["task"])
        status["tasks"][i]["state"] = "done" if ok else "failed"
        if not ok:
            status["state"] = "failed"
            status["message"] = f"stopped at pill {i + 1}: {t['task']}"
            queue_files.write_status(plan["id"], status)
            print("    !!", status["message"])
            return

    status["state"] = "finished"
    status["message"] = f"all {n} pills placed"
    queue_files.write_status(plan["id"], status)
    print("    all done")


def watch():
    '''Forever: take the next confirmed plan and run it. Two loops can't take the same plan (queue_files).'''
    print("Robot ready: waiting for prescriptions confirmed on the phone..." + (" [DRY RUN]" if DRY_RUN else ""))
    for plan_id in queue_files.expire_plans(max_age_s=0):          # confirmed before I started: never run
        print(f"    old plan {plan_id} removed from the queue (confirmed before the robot was ready)")
    while True:
        for plan_id in queue_files.expire_plans(max_age_s=MAX_PLAN_AGE_S):
            print(f"    plan {plan_id} too old, removed from the queue")
        path, plan = queue_files.take_next_plan()
        if plan is None:
            time.sleep(1)
            continue
        try:
            run_plan(plan)
        except Exception as e:             # never let one plan kill the loop
            print("    !! plan crashed:", e)
            queue_files.write_status(plan["id"], {"state": "failed", "message": f"crash: {e}", "tasks": []})
        queue_files.plan_done(path)


def check_setup():
    if not DRY_RUN and not os.path.exists(MY_ROLLOUT):
        raise FileNotFoundError(f"my_rollout.py not found: {MY_ROLLOUT}")


def main():
    check_setup()
    watch()


if __name__ == "__main__":

    main()
