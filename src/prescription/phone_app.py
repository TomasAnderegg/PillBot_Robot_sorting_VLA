'''
Page for my phone: I take a photo of the prescription, check what was read, correct it if needed,
and press Confirm: the robot starts right away, I have nothing else to do.
Gradio runs on the PC, the phone only opens the page in its browser.

On Windows, this script also starts the robot loop (robot_queue.watch) in the background,
so ONE command is enough. In WSL it can't reach the robot (COM4): run robot_queue.py on Windows.

Run (Windows PowerShell, conda env lerobot_gpu), from this folder:
    python phone_app.py --share --password XXX   -> open the gradio.live link on the phone
    python phone_app.py                          -> or http://<PC IP>:7860 on the same Wi-Fi
    add --dry                                    -> the robot does not move, the tasks are only printed
'''

import os
import shutil
import socket
import sys
import threading
import time
import traceback

import gradio as gr

import queue_files
import robot_queue
from prescription_parser import SLOTS, SLOT_TO_SYMBOL, plan_table, table_to_tasks
from read_photo import photo_to_tasks

HEADERS = ["pill"] + [f"{slot} ({SLOT_TO_SYMBOL[slot]})" for slot in SLOTS]
EMPTY_TABLE = [["", 0, 0, 0, 0]]
STATE_ICON = {"todo": "▫️", "running": "🦾", "done": "✅", "failed": "❌"}
PHOTO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photos")


def plan_text(plan):
    '''Errors, warnings and the pills to prepare, for the phone.'''
    lines = []
    if plan["ok"]:
        pills = {}
        for t in plan["tasks"]:
            pills[t["pill"]] = pills.get(t["pill"], 0) + 1
        needed = ", ".join(f"{n}× {pill}" for pill, n in pills.items())
        lines.append(f"✅ {len(plan['tasks'])} pills to place ({needed}). Check the table, then confirm.")
    lines += [f"❌ {e}" for e in plan["errors"]]
    lines += [f"⚠️ {w}" for w in plan["warnings"]]
    return "\n\n".join(lines)


def show_plan(plan):
    tasks = "\n".join(f"{i + 1}. {t['task']}" for i, t in enumerate(plan["tasks"]))
    table = plan_table(plan) or EMPTY_TABLE
    return plan_text(plan), table, tasks, "\n".join(plan["ocr_lines"]), gr.update(interactive=plan["ok"]), plan


def save_photo(photo, plan):
    '''Keeps every photo and what the OCR read in photos/: to debug, and later a real test set.'''
    os.makedirs(PHOTO_DIR, exist_ok=True)
    name = time.strftime("%Y%m%d_%H%M%S")
    shutil.copy(photo, os.path.join(PHOTO_DIR, name + os.path.splitext(photo)[1]))
    with open(os.path.join(PHOTO_DIR, name + ".txt"), "w", encoding="utf-8") as f:
        f.write("--- OCR\n" + "\n".join(plan["ocr_lines"]))
        f.write("\n--- errors\n" + "\n".join(plan["errors"]))
        f.write("\n--- warnings\n" + "\n".join(plan["warnings"]) + "\n")


def read_button(photo):
    if photo is None:
        return "Take or choose a photo first.", EMPTY_TABLE, "", "", gr.update(interactive=False), None
    try:
        plan = photo_to_tasks(photo)
        save_photo(photo, plan)
        return show_plan(plan)
    except Exception as e:                       # show the real problem on the phone, not just "Error"
        traceback.print_exc()
        return f"❌ {type(e).__name__}: {e}", EMPTY_TABLE, "", "", gr.update(interactive=False), None


def update_button(table, plan):
    ocr = plan["ocr_lines"] if plan else []
    return show_plan(table_to_tasks(table, ocr_lines=ocr))


def confirm_button(table, plan):
    ocr = plan["ocr_lines"] if plan else []
    plan = table_to_tasks(table, ocr_lines=ocr)      # what is on the screen is what the robot does
    if not plan["ok"]:
        return show_plan(plan) + (None, "❌ Not sent: fix the errors first.")
    queue_files.send_plan(plan)
    shown = list(show_plan(plan))
    shown[4] = gr.update(interactive=False)          # one tap = one plan: no duplicates in the queue
    return tuple(shown) + (plan["id"], f"📨 Sent to the robot (plan {plan['id']}).")


def refresh(plan_id):
    '''Called every 2 s: shows where the robot is.'''
    if plan_id is None:
        return gr.update()
    status = queue_files.read_status(plan_id)
    if status is None:
        return gr.update()
    tasks = "\n".join(f"{STATE_ICON.get(t['state'], '')} {t['task']}" for t in status["tasks"])
    return f"**{status['state']}**: {status['message']}\n\n{tasks}"


def build_page():
    with gr.Blocks(title="Prescription → robot") as page:
        gr.Markdown("## 💊 Prescription → pill organizer")
        photo = gr.Image(label="1. Photo of the prescription", sources=["upload"], type="filepath", height=320)
        read_btn = gr.Button("2. Read the prescription", variant="primary")
        info = gr.Markdown()
        table = gr.Dataframe(headers=HEADERS, datatype=["str"] + ["number"] * 4, type="array",
                             interactive=True, label="Pills per compartment (you can correct it)")
        update_btn = gr.Button("Update the tasks from the table", size="sm")
        tasks = gr.Textbox(label="Robot tasks (one pill each)", lines=6, interactive=False)
        with gr.Accordion("OCR text", open=False):
            ocr_text = gr.Textbox(lines=10, interactive=False, show_label=False)
        confirm_btn = gr.Button("3. Confirm and send to the robot", variant="stop", interactive=False)
        status = gr.Markdown()

        plan = gr.State(None)
        plan_id = gr.State(None)
        outputs = [info, table, tasks, ocr_text, confirm_btn, plan]

        read_btn.click(read_button, photo, outputs)
        update_btn.click(update_button, [table, plan], outputs)
        confirm_btn.click(confirm_button, [table, plan], outputs + [plan_id, status])
        gr.Timer(2).tick(refresh, plan_id, status)
    return page


def pc_ip():
    '''IP of this PC on the Wi-Fi (the address the phone needs, not 0.0.0.0). Nothing is sent.'''
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "<your PC IP, see ipconfig>"
    finally:
        s.close()


def start_robot():
    '''Robot loop in the background: a confirmed plan starts within a second, nothing to launch by hand.'''
    if sys.platform != "win32":
        print("\n!!! Not on Windows (WSL?): the robot (COM4) is not reachable from here.")
        print("!!! Run  python robot_queue.py  in Windows PowerShell, or run this app on Windows.\n")
        return
    robot_queue.check_setup()
    threading.Thread(target=robot_queue.watch, daemon=True).start()


def main():
    start_robot()
    print(f"\n>>> On the phone (same Wi-Fi), open:  http://{pc_ip()}:7860   (not 0.0.0.0)\n")
    share = "--share" in sys.argv
    auth = None
    if "--password" in sys.argv:
        auth = ("robot", sys.argv[sys.argv.index("--password") + 1])
    build_page().launch(server_name="0.0.0.0", server_port=7860, share=share, auth=auth)


if __name__ == "__main__":

    main()
