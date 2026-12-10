# PillBot: 

What if Physical AI could find its way into our everyday lives, beyond factories and industrial applications ?

My goal was to help my mom sort my aunt's weekly medication into a pill organizer. With an SO-101 robotic arm and some hardware at my disposal, I decided to turn this into an opportunity to deepen my knowledge and put several areas of Robot Learning into practice.

PillBot is an end-to-end application built with the [LeRobot](https://github.com/huggingface/lerobot) framework, exploring:

- **Teleoperation** for collecting demonstrations
- **Imitation learning**
- **Vision-Language-Action models** (SmolVLA) and **fine-tuning**
- **DAgger** for iterative policy correction
- **MuJoCo simulation**

Getting a robot to pick up a pill is one thing. Getting it to understand *which* pill it should pick, and reliably place it in the right compartment, is another.

Through countless experiments, unexpected behaviors and failed attempts, I got to explore the challenges of bringing learning-based robotics from theory to physical interaction. The result is a small but meaningful application of Robot Learning in everyday life, and a project that taught me as much about understanding failures as it did about building working systems.



<p align="center">
  🎬 <a href="https://drive.google.com/drive/folders/1Qt-5gG7LgJiTcgfU9urBh9rT0ObvU2n1?usp=sharing">Videos</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/TomasAnderegg/pill_sorting_full_ft_a100_v3_dagger60">Best model</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/datasets/TomasAnderegg/pill_sorting_big_datav3_dagger_60">Dataset</a> &nbsp;|&nbsp;
  📄 <a href="documentation/design_final.md">Full report (design_final.md)</a>
</p>

<p align="center">
  <img src="assets/cover_robot_vla_PillBot.png" alt="The SO-101 arm next to the pill organizer, with coloured Lego bricks and real pills on the mat" width="519">
</p>

---

## Why

For over 10 years, I have lived with my aunt, who is disabled and epileptic. My mom looks after her, and nurses sometimes help prepare her medication in daily pill organizers, but pills regularly end up in the wrong compartment. For someone with epilepsy, that is a serious problem. I wanted to know whether a low-cost robot arm could help my mom fill the organizer correctly.

## What it does

1. **Read the prescription.** I photograph it with my phone; OCR and a strict parser turn it into one task per pill, for example *"Put the amox pill in the circle compartment."* (morning → circle, noon → cross, evening → triangle, night → square). The parser refuses to guess: unknown drugs, half tablets or missing times give an error, and nothing runs until I press **Confirm**.
2. **Show the robot only the right pill.** A YOLO11s detector trained on my own pills finds every pill in the wrist-camera image. The target is painted with its colour and the others are erased.
3. **Pick and place.** SmolVLA, post-trained on my own teleoperated demonstrations, moves the SO-101 arm to put the pill in the compartment.

<p align="center">
  <img src="assets/robot_vla_pipeline.png" alt="Pipeline: prescription photo, Tesseract OCR and parser with user validation produce the instructions; YOLO masks the camera observations; SmolVLA outputs the actions for the SO-101 arm" width="100%">
</p>

## Results (updated soon)

**Real robot, 12 trials per configuration** (training tasks only, same pill positions for every configuration). The evaluation is still running, towards 24 trials per configuration.

| Configuration | Located ↑ | Grasped ↑ | Placed ↑ | **Success ↑** |
|---|:---:|:---:|:---:|:---:|
| A: Lego bricks, no masking | 1/12 | **12/12** | **11/12** | 1/12 |
| B: Lego bricks, colour masking | **9/12** | 8/12 | 8/12 | **8/12** |
| C: Real pills, no masking | 2/12 | 1/12 | 0/12 | 0/12 |
| D: Real pills, YOLO masking | 7/12 | **3/12** | 0/12 | 0/12 |
| E: Real pills, YOLO masking + DAgger fine-tune | **9/12** | **3/12** | 0/12 | 0/12 |

*Located: the gripper goes to the requested pill first. Grasped: any pill is lifted. Placed: any pill ends in the right compartment. Success: the requested pill ends in the right compartment within 60 s.*

## What I learned

- **The VLA knows *how* to sort, not *which* pill.** Without masking, the robot grasps a brick every time and drops it in the right compartment 11 times out of 12, but it is almost never the requested one (1/12). An offline counterfactual test gives the same picture: changing only the colour word in the prompt, the policy heads for the requested pill 34 % of the time, against 25 % by chance. This matches the failure mode described by [Emukpere et al. (2026)](https://arxiv.org/abs/2602.24143).
- **Masking fixes the choice.** Hiding the other pills from the camera raises success on bricks from 1/12 to 8/12, and on real pills the robot goes to the right pill first in 9/12 trials instead of 2/12.
- **Real pills are the next challenge.** They are much smaller than the Lego bricks, and the robot does not manage to grasp and place them yet (0/12). More real-pill demonstrations are the next step, for future work...

## Setup

| | |
|---|---|
| Robot | SO-101 arm (LeRobot), teleoperated with the leader arm |
| Camera | One wrist camera, 640 × 480, 30 fps |
| Policy | [SmolVLA](https://arxiv.org/abs/2506.01844), full fine-tune on ~360 teleoperated episodes, then DAgger on real pills |
| Detector | YOLO11s, trained on frames from my own pill datasets |
| Simulation | 1:1 MuJoCo replica of the real table, calibrated joint by joint |
| Training | Google Colab, A100 (see report for more details) |

## Repository structure
```
.
├── src/
│   ├── post_train.ipynb             # Datasets, mixes and SmolVLA post-training (Colab)
│   ├── debug.ipynb                  # Counterfactual colour tests, dataset tools
│   ├── yolo_post_train.ipynb        # YOLO pill detector training
│   ├── eval.py                      # Closed-loop evaluation in MuJoCo
│   ├── transfer.py, utils.py        # Real ↔ MuJoCo joint conversions and calibration
│   ├── random_pill_pos.py           # Random pill layouts in simulation (Claude)
│   ├── pill_masking_artisanal/
│   │   ├── my_rollout.py            # Real-robot rollout with YOLO masking
│   │   ├── pill_masking.py          # YOLO colour boxes + HSV masking
│   │   └── eval_robot.py            # Real-robot evaluation: plan, run, log results (Claude)
│   └── prescription/                # Prescription → robot tasks (Claude)
│       ├── phone_app.py             # Phone page (Gradio): photo, table to check, Confirm; starts the robot loop
│       ├── read_photo.py            # Photo → text (Tesseract OCR)
│       ├── prescription_parser.py   # Text → one task per pill, with the safety checks
│       ├── queue_files.py           # queue/ folder shared by the phone app and the robot
│       ├── robot_queue.py           # Robot loop: runs my_rollout.py once per pill
│       ├── test_prescription.py     # 27 tests: what must be read, what must be refused
│       ├── sample_prescription.jpg  # Fake prescription to try the app
│       └── README.md                # How to run the app, safety rules
├── scene/                           # MuJoCo XML: SO-101, table, pill organizer, pills
├── documentation/design_final.md    # Full report: method, calibration, experiments
└── assets/                          # Images used in this README
```

*(Claude)*: code written by Claude from my design and specifications.

## Quick start

```bash
git clone https://github.com/TomasAnderegg/Robot_sorting_VLA.git
cd Robot_sorting_VLA
pip install -r requirements.txt
```

Run one pill on the real robot, with YOLO masking:

```bash
cd src/pill_masking_artisanal
python my_rollout.py --masking=yolo \
  --strategy.type=base \
  --policy.path=TomasAnderegg/pill_sorting_medoc_dagger_mix_v2_model \
  --robot.type=so101_follower --robot.port=COM4 --robot.id=<your_robot_id> \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, fourcc: MJPG}}" \
  --task="Put the nast pill in the square compartment." \
  --duration=60
```

Reproduce the real-robot evaluation:

```bash
python eval_robot.py plan   # random pill layouts + placement sheets
python eval_robot.py run    # runs the trials one by one, results in eval_results.csv
```

## References

1. Shukor et al. (2025). *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics*. [arXiv:2506.01844](https://arxiv.org/abs/2506.01844)
2. Emukpere, Deffayet & Renders (2026). *Robust Skills, Brittle Grounding: Diagnosing Restricted Generalization in Vision-Language Action Policies via Multi-Object Picking*. [arXiv:2602.24143](https://arxiv.org/abs/2602.24143)
3. Omaisan & Mohamed (2025). *Towards Accessible Physical AI: LoRA-Based Fine-Tuning of VLA Models for Real-World Robot Control*. [arXiv:2512.11921](https://arxiv.org/abs/2512.11921)
4. [LeRobot](https://huggingface.co/docs/lerobot) · [MuJoCo](https://mujoco.readthedocs.io/en/stable/python.html) · [SO-101 model from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)
