# Prescription → robot tasks

I take a photo of the prescription with my phone, the PC reads it, I check it on the phone,
I press Confirm, and the SO-101 fills one day of the pill organizer, one pill per rollout.
Nothing to do after Confirm: the pills are assumed to be in the taped area already.

```
phone ──photo──► phone_app.py ──► read_photo.py (Tesseract) ──► prescription_parser.py
  ▲                  │                                              (pill, compartment, how many)
  │   check/correct  │ confirm
  └──── status ◄─────┴──► queue/ ──► robot loop (started by phone_app) ──► my_rollout.py --task="Put the amox pill in the circle compartment."
```

| File | What it does |
|---|---|
| `prescription_parser.py` | text → pills per compartment → tasks, with the safety checks |
| `read_photo.py` | photo → text (EXIF rotation, resize, Tesseract), retries the photo turned if no drug is found |
| `phone_app.py` | Gradio page for the phone: photo, table to correct, confirm, live status. Starts the robot loop |
| `queue_files.py` | the `queue/` folder shared by the phone app and the robot |
| `robot_queue.py` | the robot loop: runs `../pill_masking_artisanal/my_rollout.py` once per pill (started by `phone_app.py`) |
| `test_prescription.py` | 27 tests: what must be read, what must be refused |
| `sample_prescription.jpg` | fake prescription: 1 amox (morning), 1 ibu (noon), 1 cal (evening), 1 nast (night) |

## Install (once, on Windows: the robot is on COM4)

1. Tesseract for Windows: https://github.com/UB-Mannheim/tesseract/wiki, and tick French + German in
   "Additional language data". `find_tesseract()` finds it in Program Files or AppData.
2. `conda activate lerobot_gpu` then `pip install pytesseract gradio pillow-heif pytest`

## Run (Windows PowerShell, from this folder)

```
python phone_app.py --share --password XXX         # open the gradio.live link on the phone
python phone_app.py --share --password XXX --dry   # same, but the robot does not move (test)
```

One command: `phone_app.py` also starts the robot loop. Photo, then Read, then Confirm, and the robot starts.
(In WSL the app works but cannot reach the robot: then run `python robot_queue.py` in Windows PowerShell too.)

## To set

- `robot_queue.py`: `POLICY_PATH` = the checkpoint you use with `my_rollout.py`. Also check `COM4`, the camera index and `DURATION_S`.
- `prescription_parser.py`: the full name of nast in `PILL_NAMES`.

## Rules: refuse instead of guessing

- A drug not in `PILL_NAMES` with a dosage (`Paracetamol 500 mg 1-0-1-0`) gives an error. It is never dropped silently.
- A half tablet (`½-0-1-0`, `1/2 cp`) gives an error, because the robot cannot split pills.
- A frequency with no times (`3x/jour`, `twice daily`) gives an error, because it doesn't say which compartment.
- A drug with no dosage, more than 4 pills of one drug in one slot, or a full compartment gives an error.
- A time word with no pill unit (`Rue du Midi 12`) only gives a warning.
- A task in one of the 4 cells left out of training gives a warning (generalisation cell).
- The robot runs the table that is on the phone when I tap **Confirm**, including my corrections.
- Treatment duration ("pendant 7 jours") is ignored: one plan fills one day box.
