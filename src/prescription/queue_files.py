'''
The phone app and the robot are 2 different scripts, so they talk through a folder:

    queue/pending/<id>.json    plan confirmed on the phone, waiting for the robot
    queue/running/<id>.json    plan the robot is doing now
    queue/done/<id>.json       plan finished
    queue/status/<id>.json     where the robot is, read by the phone every 2 s

The app never waits for the robot, and if the robot script crashes the confirmed plan is still there.
'''

import json
import os
import time

QUEUE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "queue")


def folder(name):
    path = os.path.join(QUEUE_DIR, name)
    os.makedirs(path, exist_ok=True)
    return path


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)        # the other script never reads a half-written file


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def send_plan(plan):
    write_json(os.path.join(folder("pending"), plan["id"] + ".json"), plan)
    status = {"state": "queued", "message": "sent, the robot starts in a second",
              "tasks": [{"task": t["task"], "state": "todo"} for t in plan["tasks"]]}
    write_status(plan["id"], status)


def expire_plans(max_age_s):
    '''Moves the waiting plans older than max_age_s to done/ (0 = all of them). Returns their ids.'''
    expired = []
    for name in sorted(os.listdir(folder("pending"))):
        path = os.path.join(folder("pending"), name)
        if not name.endswith(".json") or time.time() - os.path.getmtime(path) < max_age_s:
            continue
        try:
            os.replace(path, os.path.join(folder("done"), name))
        except FileNotFoundError:
            continue
        plan_id = name[:-len(".json")]
        write_status(plan_id, {"state": "expired", "message": "too old, not sent to the robot: confirm again",
                               "tasks": []})
        expired.append(plan_id)
    return expired


def take_next_plan():
    '''
    Oldest confirmed plan, or (None, None). The plan is moved to running/ first: if two robot loops
    run at the same time (phone_app + robot_queue.py), only one of them gets it.
    '''
    files = sorted(f for f in os.listdir(folder("pending")) if f.endswith(".json"))
    for name in files:
        running = os.path.join(folder("running"), name)
        try:
            os.replace(os.path.join(folder("pending"), name), running)
        except FileNotFoundError:           # the other loop took it first
            continue
        return running, read_json(running)
    return None, None


def plan_done(path):
    os.replace(path, os.path.join(folder("done"), os.path.basename(path)))


def write_status(plan_id, status):
    write_json(os.path.join(folder("status"), plan_id + ".json"), status)


def read_status(plan_id):
    path = os.path.join(folder("status"), plan_id + ".json")
    if not os.path.exists(path):
        return None
    return read_json(path)
