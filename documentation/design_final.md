# PillBot
## Abstract
## 1. Introduction
### Context: 

For over 10 years, I have lived with my disabled aunt. She cannot talk or walk properly and she thinks like a child. She needs extra care and my mom looks after her. Nurses sometimes come to our house to help my mom with basic tasks such as washing and feeding my aunt and preparing her medication in dedicated boxes. However, they often make mistakes and put the wrong medication in the wrong box, which is a serious problem since my aunt is epileptic.

This gave me an idea: why not building a robotic system that helps my mom prepare the medication boxes ?

### Problem breakdown:

First, we need to understand the boxes. Each box represents one day and has 4 compartments: morning, noon, evening and night. Every day, my aunt has to take pills but not at the same times of the day: on Mondays she takes 2 pills in the morning and 1 at night, on Tuesday only at noon etc. This schedule is fixed and does not change from one week to the next.

The difficulty is that, even for the nurses, putting the pills in the right compartments can be tricky because the pills are hard to tell apart. For this project, I will start simple and then gradually add complexity (or at least mention what will be future implementations): the pills will have different colours so that thex can be distinguished. 

Finally, once each box is filled with the correct pills for its day, all the boxes must be stacked in the correct order, from Monday to Sunday. 

Before stating, I need to define: 
1. The dimensions of the containers and of the gripper (including the wrist's position error).
2. The model: SmolVLA because it is adapted for SO101 arm, efficient with low cost hardware and open source.
3. The dataset to create(define one episode e.g. is it going to be a full sorting day ?) recorded with an egocentric wrist camera while teleoperating with my leader arm.
4. The resource I have available
5. Post training process with the dataset
6. Learn to use Mujoco and implement the scene in Mujoco to finally run the evaluation on it.
7. Establish the evaluation protocol 

### Research questions
1. How can my robot help my mom to autonomously sorts some medications based on a prescription into a pill organizer for a single day ?
2. How post-training a model affects tasks performance using home made dataset ?

### Assumptions
For this project:

1. All pills have different colours so that they are clearly visible.
2. All pills are considered solid and compact. 
3. All pills are considered to be Lego at first for easy manipulation and visual recognition. It is a good proxie with dimensions: 3.1cm length, 1.5cm width and 1cm height. Easy for the SO101 arm to pick and compatible with the compartement dimensions. 
## 2. Method
### 2.1 Setup & Dataset protocol
#### Setup:

1. Scene: The robot stands on a black table. In front of it, a 20x20 cm area marked with white tape and the same environment is reproduced in Mujoco. The pills are always placed inside this fixed area: the robot should (hopefully) succeed when a pill is inside it and will mostly fail when it is outside.

2. Camera: the only camera is the robot's egocentric wrist camera. 

3. Start: the robot starts around the folded pose. The pills are placed in a random order inside the area, they may be next to each other but never on top of each other.

4. End: an episode is done when the task is completed i.e., the pill is in the right compartment.

5. Instruction: always "Put the {colour} pill in the {compartment} compartment."
 

Compartment labels: the camera quality is too low to read the text labels (morning, noon, evening, night) so I replaced them with symbols which are much easier to recognise on camera: morning -> circle, noon-> cross, evening -> triangle and night -> square.

#### Train and test cells:
Each (colour, compartment) combination is a cell. For each colour, one cell is held out as a test cell: this combination never appears during training so that testing on it measures the model's understanding. This gives 12 train cells and 4 test cells (the instructions are listed in the Appendix).

#### Recording plan:
- For each train cell (e.g., "Put the red pill in the circle compartment."), I recorded 25 episodes, each with the pill at a random position in the area. This gives 3 x 25 = 75 episodes per colour and with 4 colours, 4 x 75 = 300 training episodes. At 27 s per episode, the dataset lasts about 2h14.
- The starting position of the robot has been randomized around the folded pose to avoid the folded pose problem.
- Instead of recording a specific task (e.g. "Put the red pill...") at once, I recorded all the tasks (e.g. "Put the red pill...", "Put the blue pill...", etc.) one after another so the lighting of the environment is evenly distributed for all the recordings.
- I also recorded episodes where a pill is already inside a compartment but not the one on the task.
- I also recorded episodes to simulate failure and the recovery from them

### 2.2 Simulation with MuJoCo + scene
Mujoco is a physics engine that reads a description of a world (environment) from an XML file. In this file, we describe the objects: their shape, color, mass, position etc. Mujoco will apply the physics: makes the objects fall, collide or get pushed. 

The different objects to simulate:
1. My SO101 arm (exists already: https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)
2. The table where the arm is
3. Pill organizer 
4. Pills of different colours 
5. Camera on the wrist of the arm (included on the SO101 arm XML file)

The Mujoco code follows the tutorial in the Mujoco Python documentation and its Jupyter notebook [1,7].

To reproduce the scene as faithfully as possible, I needed to locate the robot's main (base) axis. I then took several measurements to map the scene into my simulation along with the exact sizes of the objects: pill organizer, pills, taped area and distance to the robot.

<p align="center">
  <img src="../assets/scene_measurment.jpeg" width="500">
  <img src="../assets/scene_mujoco.png" width="500">
</p>

A function places the pills at random position inside the area at each episode. I tested the simulation by replaying episode 0 (from the dataset `so101_pill_sorting_merged_v2`), i.e., by sending Mujoco the actions recorded during that episode. The task is to pick the red pill and put it in the circle compartment. The replay reproduced the recorded movement and placement closely, not perfectly so the simulation was ready.

In order to replicate as faithfully as possible the scene, I needed to change the colour of the SO101 robot. In the previous version, the robot was yellow whereas mine is white. This created confusion during the policy deployment both on simulation and on my real hardware. Once the colour changed, a noticeable change occurred with the new dataset.

### 2.3 Sim-to-real calibration
#### Joint mapping
The pose of the simulated arm must match the real one. I read the real joint values live (via a LeRobot command line), convert them to Mujoco's unit (degrees to radians) and implement a transform that maps the real joint values to Mujoco's, including the corrected offsets.


Follower : Range recorded during LeRobot calibration (in ticks):

| Name          |  Min |  Pos |  Max |
|---------------|-----:|-----:|-----:|
| shoulder_pan  |  688 | 1988 | 3235 |
| shoulder_lift |  828 |  844 | 3237 |
| elbow_flex    |  904 | 3107 | 3115 |
| wrist_flex    |  847 | 2875 | 3198 |
| gripper       | 2016 | 2046 | 3530 |

Leader: Range recorded during LeRobot calibration (in ticks): 

| Name          |  Min |  Pos |  Max |
|---------------|-----:|-----:|-----:|
| shoulder_pan  |  788 | 2096 | 3357 |
| shoulder_lift |  820 |  839 | 3214 |
| elbow_flex    |  942 | 3157 | 3166 |
| wrist_flex    |  782 | 2527 | 3109 |
| gripper       | 2032 | 2046 | 3244 |

Mujoco: Joint ranges (in radians):

| Name          |  Min (rad) | Pos |  Max (rad) |
|---------------|-----------:|:---:|-----------:|
| shoulder_pan  |   -1.91986 |  –  |    1.91986 |
| shoulder_lift |   -1.74533 |  –  |    1.74533 |
| elbow_flex    |   -1.69    |  –  |    1.69    |
| wrist_flex    |   -1.65806 |  –  |    1.65806 |
| gripper       |   -0.17453 |  –  |    1.74533 |

Follower vs Mujoco: Angle spans (in degrees):

| Name          | Real span (°) | MuJoCo span (°) | Gap (°) |
|---------------|--------------:|----------------:|--------:|
| shoulder_pan  |        223.85 |          220.00 |    3.85 |
| shoulder_lift |        211.72 |          200.00 |   11.72 |
| elbow_flex    |        194.32 |          193.66 |    0.66 |
| wrist_flex    |        206.63 |          190.00 |   16.63 |
| gripper       |        133.06 |          110.00 |   23.06 |

The simulated arm must faithfully follow the real followers arm, so I take the measured values and map them to Mujoco's. The motors use 12 bits encoders, so 360° corresponds to 4096 ticks. The gripper opens by ~133°.

The tranform function from Hardware to LeRobot software (in percentage of the joint span):

$$
f(x) = \frac{x - \mathrm{val}_{\min}}{\mathrm{val}_{\max} - \mathrm{val}_{\min}} \times 100\%
$$

NB: This formula only applies to the gripper, the other joints use degrees.


The tranform function from LeRobot software to Mujoco (gripper):

$$
\begin{aligned}
g_d(x) &= 1.3306x - 10 \; (^\circ)
\qquad
g_r(x) &= 0.02322x - 0.174 \; (\mathrm{rad})
\end{aligned}
$$

g_d(x) = 1.3306*x - 10 (°) 
g_r(x) = 0.02322*x - 0.174  (rad) 

The result is then clipped to Mujoco's range. Since the real gripper spans 133°, the Mujoco ranges goes from -10° (lower bound) to $-10° + 133° \approx 123°$. The mapping is therefore the line through the two points (0,-10°) where the closed gripper (0%) is shifted by -10° in the simulation and (100,123.06°). 

NB: 
- In the SO101 XML, the actuator ranges are in radians but LeRobot's config uses degrees. During calibration, I must make sure that Mujoco's values match those of my hardware.
- MJCF files read angles in degrees by default, but this one uses radians because of `<compiler angle="radian" meshdir="assets" autolimits="true"/>`

To check for a measurement bias between the simulation and the real hardware, I put the robot in the same pose twice and compared the real jont values with Mujoco's:


| Name          | Real, try 1 (°) | Real, try 2 (°) | MuJoCo (°) | \|try 2 − try 1\| (°) |
|---------------|----------------:|----------------:|-----------:|----------------------:|
| shoulder_pan  |           -2.95 |            0.75 |          0 |                   3.7 |
| shoulder_lift |           -1.93 |           -0.35 |          0 |                   1.6 |
| elbow_flex    |            6.68 |            3.34 |          0 |                   3.3 |
| wrist_flex    |            2.77 |            4.00 |          0 |                   1.2 |
| wrist_roll    |           -0.22 |            3.56 |          0 |                   3.8 |

Based on those observations, I concluded that there is no significant bias between the real robot and Mujoco except for the gripper. During the hardware calibration (recording the min and max of each joint), the closed gripper is set to 0, whereas in Mujoco a gripper value of 0 does not correspond to fully closed but slightly open which creates an offset. Reproducing the Mujoco pose twice on the real robot, I read 9.57% and 9.41% for the gripper, both corresponding to 0° in Mujoco. The formula $g_{d}(x=9.41) \approx 2.5°$ which is negligible: it is the smaller than the largest try to try difference in the table (~4°).

Sign check: startinf from pose A, I moved each arm joint on the real robot, then matched it in the Mujoco viewer. The sim value had the same sign for all 5 joints.

Checks:
- Compare the recorded camera video with the Mujoco replay side by side. If the poses differ at the same moment, my mapping (unit, sign or gripper formula) is wrong for that joint.
- Compare every converted value with its joint's 'ctrlrange'. If many values are outside, either the mapping is wrong or the real arm went beyond the simulation's limits (possible for wrist_flex and the gripper, given the span table).

#### Correcting the sim-to-real offsets
##### Pill explosion diagnosing:
Implementing the geometries from the real measurements of the setup led to the following rendering in Mujoco: 

<p align="center">
  <img src="../assets/so101_and_scene_but_not_yet_there_disappear_2.gif" alt="Offset-Free Tracking Demo" width="80%">
</p>
gif: so101_and_scene_but_not_yet_there_disappear_2.gif


The red pill suddenly vanished. This comes from the simulator's physics: the gripper presses the pill against the compartment and the resulting force launches the pill. Printing the red pill's position over the whole episode and focusing on the "explosion" shows that it jumps from around [0.2 -0.08 0.03] m to  [9.19, 0.41, 1.14] m. This reveals two position errors: the gripper does not reach the right compartment (in episode 0, the robot has to put the red pill in the circle compartment) and the gripper is too low (z-axis) so it touches the compartment and makes the pill explode.

I rewatched the real recording at this exact moment to check whether my gripper was that low and whether the pill touched the compartment. It did not which confirms the position errors: in simulation, the gripper was off by a few centimetres. 

First, I visualised the gripper's contact point (a Mujoco site) to check whether the author of the model file had placed it at the tip of the gripper: 

<p align="center">
  <img src="../assets/so101_and_scene_but_not_yet_there_4.gif" alt="Offset-Free Tracking Demo" width="80%">
</p>
gif: so101_and_scene_but_not_yet_there_4.gif


The contact point's position is acceptable so the error probably comes from the commands my script sends to Mujoco.

###### xy plane: shoulder_pan offset:
To check whether the problem comes from a calibration error, I compared real and simulated positions. I selected a frame of the recording where the gripper is exactly above the circle compartment:

<p align="center">
  <img src="../assets/so101_above_circle_comp.png" alt="Offset-Free Tracking Demo" width="80%">
</p>

Assuming the Mujoco scene maps the real one correctly, the circle symbol is at [0.3545  0.01275 0.0085 ] m so the real gripper is at x = 0.3545m and y = 0.01275m. To get the simulated position, I first extracted the index of that frame with $ idx = fps * t_{s}$ where $t_{s}$ is the time in the recording at which the gripper is at the reference position and $fps = 30$ Hz. I took the follower arm's joint values at that frame, converted them to radians and passed them to Mujoco's kinematics function to get the position Mujoco would have produced. The simulated position is [ 0.33657445 -0.03025805  0.0109119] with x = 0.33657445m and y = -0.03025805m. This confirms a mismatch between the real and simulated values so the calibration needs to be corrected.

I focused first on the gripper's position in the xy plane and computed the angle error between the real and simulated positions:
$$
\theta_{error} = \theta_{real} - \theta_{sim} = 7.18°
$$

where $\theta_{real} = arctan(0.0127/0.3545) = 2.05°$ and $\theta_{sim} = arctan(-0.0302/0.3365) = -5.13°$.

To check whether the error propagates with distance, I repeated the experiment with the square compartment, thr farthest one. I selected the grame of episode 30 where the gripper is exactly above the square symbol and proceeding the same way, I obtained: 

$$
\theta_{error} = \theta_{real} - \theta_{sim} = 5.77°
$$

where $\theta_{real} = arctan(-0.0667/0.3540) = -10.56°$ and $\theta_{sim} = arctan(-0.0978/0.3310) = -16.33°$.

The error has the same order of magnitude as for the circle. Next, I had to find which joint was responsible. My initial visual calibration had already highlighted a few potentially problematic joints and the one that drives motion in the xy plance is shoulder_pan. I substracted from it an offset equal to the mean of the errors (for the circle and square), which makes the simulation match reality, as the video shows:

<p align="center">
  <img src="../assets/so101_problem_xy_plan_solved_offset.gif" alt="Offset-Free Tracking Demo" width="80%">
</p>
gif: so101_problem_xy_plan_solved_offset.gif

###### z-axis: shoulder_lift offset:

The video still shoes the problem on the z-axis which causes the pill explosion that does not happen in the real recording. I used the same process to find the offset to apply to a specific joint. As a reference, I took a frame of episode 0 where the gripper tip touches the table so I can easily say that the gripper is at z = 0m at that frame:

<p align="center">
  <img src="../assets/so101_gripper_z_reference_irl.png" alt="Offset-Free Tracking Demo" width="80%">
</p>

From the index of that frame, I extracted the robot's joint values, converted them and applied forward kinematics to get the position Mujoco would have produced: $ z_{sim} = -0.8 cm$. Resulting in an error for episode 0:

$$
z_{error} = z_{real} - z_{sim} = 0.8 cm
$$

where $z_{real} = 0 cm$ and $z_{sim} = -0.8 cm$.

Repeating the process for another frame, in episode 30, where the gripper touches the table gives $z_{error} = 2.1 cm$.

This error corresponds to the offset I should apply to one of the joints. Three joints directly affect the gripper's z motion and could cause this error: shoulder lift, elbow flex and wrist flex.

<p align="center">
  <img src="../assets/so101_scheme_z_correction_reasoning.jpeg" alt="Offset-Free Tracking Demo" width="80%">
</p>

Two arguments help narrow down the suspects. First, a z error grows linearly with the lever arm and with the angle error introduced by the joint. As the sketch shows with $ L = R*\theta$, the longer the lever arm $R$, the more likely this joint is to propagate its angle error to the gripper. Second, in the span table of the initial calibration, shoulder_lift and wrist_flex have the largest span gaps: when a real command is out of bounds, it gets clipped in Mujoco, which introduces errors. 

For the same frames as before (episodes 0 and 30), I measured $R$ as the distance from each joint to the gripper tip:


| Joint         | R at the near pickup (ep 0) | R at the far pickup (ep 30) |
|---------------|----------------------------:|----------------------------:|
| shoulder_lift | 0.222 m                     | 0.326 m                     |
| elbow_flex    | 0.250 m                     | 0.238 m                     |
| wrist_flex    | 0.159 m                     | 0.159 m                     |
 
To find the suspect, I computed $\theta = L/R$ for each joint, using the two errors measured in episode 0 and 30 (the two main suspects being shoulder_lift and wrist_flex). If a joint carries an angle error, its two $\theta$ values (near and far pickup) should be very similar: 


| Joint         | θ at the near pickup (ep 0) | θ at the far pickup (ep 30) |
|---------------|----------------------------:|----------------------------:|
| shoulder_lift | 2.1°                        | 3.7°                        |
| elbow_flex    | 1.8°                        | 5.1°                        |
| wrist_flex    | 2.9°                        | 7.6°                        | 

As the table shows, the shoulder lift values are close to each other. However, judging the gripper's position from a video, I cannot be more precise than $\pm 1$cm:

<p align="center">
  <img src="../assets/so101_scheme_uncertainty_reasoning.jpeg" alt="Offset-Free Tracking Demo" width="80%">
</p>

This sketch shows how I computed the angle uncertainty:

$$
\theta_u = \pm \frac{L}{R}, \qquad R = \sqrt{x^2 + y^2}
$$

where $L$ is the position uncertainty and $R$ is the distance from the robot's origin to the point $(x,y)$:

The following table presents the overall results:

| Compartment | x (m) | y (m)  | R (m) | θ_u = ±L / R (L = 1 cm)    |
|-------------|------:|-------:|------:|---------------------------:|
| circle      | 0.354 |  0.013 | 0.354 | ±0.0282 rad (±1.62°)       |
| square      | 0.354 | −0.067 | 0.360 | ±0.0278 rad (±1.59°)       |

The angle uncertainty is $\approx 1.6°$. The difference between the near and far shoulder lift angles lies within this range, which makes shoulder_lift suspect number one. I therefore substracted an offset of -2.9° from this joint, which gives:

<p align="center">
  <img src="../assets/so101_problem_xyz_solved_offset.gif" alt="Offset-Free Tracking Demo" width="80%">
</p>
gif: so101_problem_xyz_solved_offset.gif

### 2.4 Resources & Data flow
My PC does not have enough compute to post-train a model, I will use Google Colab for post-training. While simulation and evaluation run on my PC. The best way I found is to go through the Hugging Face Hub: push the recorded demos to HF, load them in Colab, post-train, push the checkpoint back to HF and run Mujoco locally.
Corresponded file on GitHub: 
- post_train.ipynb (Colab): load the dataset and the VLA model from HF, post-trains the model and pushes the checkpoint to HF.
- eval.py: loads the checkpoint from HF and the angle conversion functions from utils.py, then evaluates the post-trained model on the test set, converting the joint values.

### 2.5 Post-training

| Model (HF repo) | Starts from | Dataset | Trained parts | Steps | Batch | LR  | Precision | GPU |
|---|---|---|---|---|---|---|---|---|
| `pill_sorting_post_trained_a100` | `lerobot/smolvla_base` | `so101_pill_sorting_merged_v2` | LoRA adapters (r = 64, $ \alpha $ = 64) | 10,000 | 64 | 1e-3 to 1e-4 | bf16?  | A100 |
| `pill_sorting_expert_only_A100_big_data` | `lerobot/smolvla_base` | `so101_pill_sorting_v3` | Action expert only | 20,000 | 64 | 1e-4 to 2.5e-6 | bf16 | A100 |
| `pill_sorting_vlm_unfrozen_A100` | `pill_sorting_expert_only_A100_big_data` | `so101_pill_sorting_v3` | Action expert + language model (vision frozen) | 20,000 | 64 | 3e-5 to 2.5e-6 | bf16 | A100 |
| `pill_sorting_full_ft_a100_v3_dagger60` | `lerobot/smolvla_base` | `pill_sorting_big_datav3_dagger_60` | Everything (full fine-tuning) | 20,000 | 64 | 1e-4 to 2.5e-6 | bf16 | A100 |
| `pill_sorting_colour_cf_departure_mix_ft_v2` | `pill_sorting_full_ft_a100_v3_dagger60` | `pill_sorting_colour_cf_departure_mix_v2` | Everything (full fine-tuning) | 4,000 | 64 | 1e-5 to 1e-6 (300 warmup steps) | bf16? | A100 |
| `pill_sorting_medoc_dagger_mix_v2_model` | `pill_sorting_full_ft_a100_v3_dagger60` | `pill_sorting_medoc_dagger_mix_v2` | Everything (full fine-tuning) | 48,000 | 16 × 4 grad. accum. (= 64 effective) | 1e-5 to 1e-6 (2,400 warmup steps) | bf16 | A100 |

For the first configuration, I post-trained using LoRA (via PEFT) instead of classic full fine tuning, to avoid destroying the model's pretrained knowledge. LoRA reduces the number of trainable parameters with rank 64, only 2.97M parameters are trained out of SmolVLA's 453M.

I first used a T4 GPU with batch size 32 and no mixed precision. A 100 step test gave an average of 5.5s per step. To find the bottleneck, I compared the time spent loading a batch on the CPU ('data_s') with the time spent on the forward/backward pass on the GPU ('updt_s'). With this GPU, I only had access to 2 CPU's. On average, I measured 'data_s' = 5.15s and 'updt_s' = 4.89s. To reduce these numbers, I enabled mixed precision (fp16) following the SmolVLA setup and reduced 'num_workers' to 2 (default is 4). I then measured 'data_s' = 0.0004s and 'updt_s' = 1.0s, i.e., 1.03s per step. The SmolVLA authors fine tune for a bit less than 20'000 steps which in my case would have taken just under 5h40. I chose 10'000 steps so that the model sees the data 4.8 times (4.8 epochs).

I then upgraded to an A100 with high RAM (12 CPUs). This let me match SmolVLA's batch size of 64, increase 'num_workers' to 10. The whole training took ~54min for the first configuration.

For the third second, I replicated the post-training strategy from the SmolVLA paper: I post-trained the action expert over 20'000 steps with a dataset with a total of 242137 frames.

For the third configuration, I started with the second configuration checkpoint to post-train the language model with the vision encoder frozen for an experiment.

The fourth configuration is the one I kept as the basis for the rest of the post-training configurations, where I started with the pretrained SmolVLA model and full fine-tuned the model. 

The next configuration was to experiment with the counterfactual dataset starting from the fourth configuration checkpoint. 

Finally, the last configuration corresponds to a fine-tuning with the DAgger dataset to make the robot reliable when grabbing the real medical pills. This checkpoint was used for the rest of the project.

### 2.6 Closed-loop evaluation

<p align="center">
  <img src="../assets/loop.jpeg" width="500">
</p>

As shown in the illustration, the loop has 3 blocks: the environment where the robot is (Mujoco or the real world), the conversion blocks to connect the environment and the VLA correctly and the VLA model itself.

1. Environment: as discussed in Section 2.2, the MuJoCo environment was built to be as faithful as possible to the real setting by respecting the measurements and the physics.
2. Conversion blocks: these were the most challenging part, since they required a good understanding of the input and output of both the environment and the VLA model. They let the two sides of the loop to understand each other's values. Mujoco only works with radians and the VLA with degree so the block from the environment to the VLA converts the joint values from radians to degrees, except for the gripper which needs the mapping function described in the calibration section. The other blocks does the opposite.

3. VLA model: it converts the state and images observations together with the task instruction into actions. It produces 50 actions at once (an action chunk) instead of a single action. A specific built-in function (select_action function) either generates a new chunk of 50 actions or releases the actions of the current chunk at the policy's 30 Hz frequency. This chunk generation allow the model to be called less often making it efficient. For an episode lasting at most 85.3s, 'select_action' is called 2559 times but the VLA generates actions only 52 times. The rest of the time, the action of the current chunk are executed sequentially one every 0.0333s.   

### 2.7 Visual Model

Section 3.3 shows that the policy does not reliably use the colour word to choose its target. Instead of asking the policy to make that choice, I moved it into a separate perception module: the camera image is edited at every frame so that, ideally, only the requested pill remains visible, and the policy only has to grasp.

I first built the masking with coloured Lego bricks (red, blue, yellow, green) standing in for pills. The function `frame_mask` detects each colour with HSV ranges that I measured on frames from a recorded episode. For every colour that is not the target, it builds a mask of that colour, closes small holes, and dilates it slightly to cover edges and reflections, without touching the target. It then takes a band of background around the masked regions (the "ring": a larger dilation minus the masked regions and minus any other brick) and paints the masked regions with the median colour of that band. The median is computed once per colour, so all bricks of one colour become one flat patch of background colour. The patches are still visible, but they no longer look like bricks.

<p align="center">
  <img src="../assets/pill_lego_brick_mask.png" width="90%">
</p>
<p align="center"><em><b>Figure X.</b> Colour masking with Lego bricks. Left: camera image. Right: masked image for the task "yellow": every non-target brick is replaced by a flat patch of the surrounding background colour.</em></p>

Since real pills are white, HSV ranges can no longer tell them apart. Rather than writing a new masking method, I turned the real pills back into the coloured problem that already worked, at two different moments:

1. Once, before the rollout starts `main()` rewrites the task in `sys.argv`, replacing the pill name with a colour ("Put the amox pill in the circle compartment." becomes "Put the red pill in the circle compartment."). Each pill type has a fixed colour: amox to red, cal to blue, nast to yellow, ibu to green.
2. At every frame a YOLO11s detector, fine-tuned on my own pills, finds each pill and its type. `colour_boxes` paints each detected box with its type's colour, and `frame_mask` masks every colour except the target's, exactly as with the Lego bricks.

The per-frame step runs inside LeRobot through a monkey patch: I replaced `ThreadSafeRobot.get_observation` with my own function `get_masked_observation`, which takes the raw camera image, runs YOLO, paints and masks it, and returns the masked image to the policy. This changes what the policy sees without modifying the LeRobot library. My script `my_rollout.py` rewrites the task, applies the patch, then calls LeRobot's rollout.

YOLO alone was not stable enough: a pill's predicted type changed from frame to frame, so the target masked and unmasked itself during the episode. I therefore added three mechanisms:
- A tracking method YOLO runs in tracking mode, so each pill keeps the same ID across frames.
- Votes per pill `stable_class` keeps the last 15 predicted types for each ID and uses the most frequent one.
- Target lock a pill becomes the target only after 8 votes for the target type, and stays locked until it has been out of view for 30 frames. While the locked pill is visible, it is the only one painted with the target colour: any other pill predicted as the target is painted as a distractor and masked.

The lock has two gaps. Before a target is locked, and while the locked pill is hidden (for example by the gripper), every pill predicted as the target type keeps the target colour, so two pills can briefly look like the target. I designed this approach, and Claude helped implement the voting and lock logic.

The training set has 327 images labelled in Roboflow, with 4 classes (`amox`, `cal`, `ibu`, `nast`). They come from two sources: 99 frames from 17 recorded episodes, and 228 frames saved during my own rollouts, so that the detector also sees the arm and the lighting of real deployment. The validation set has 30 frames from 4 other recorded episodes. Frames from the same episode look alike, so the effective sample is closer to 4 scenes than to 30 images, and it contains no rollout frames.

I trained YOLO11n and YOLO11s for 150 epochs at 640 px. On the validation set, mAP50-95 is nearly tied (0.794 for both). YOLO11s has a higher recall (0.90 vs 0.86) but a lower precision (0.91 vs 0.95): it misses fewer pills but produces more false detections. Each type of error has a different effect on the masked image:
- A missed pill is not painted, so it stays visible to the policy as a white pill.
- A false detection with a non-target class is painted and then masked, which leaves a flat background-coloured patch where there was no pill, as near the gripper in Figure Y. It does not attract the policy, but it adds an artefact to the image.
- A false detection with the target class keeps the target colour, and the policy may go to it. The target lock reduces this risk, because a false target must collect 8 votes before it is locked, but it does not remove it: a false target that collects 8 votes first is locked like a real one.

<p align="center">
  <img src="../assets/yolo_medoc_masking.png" width="90%">
</p>
<p align="center"><em><b>Figure Y.</b> Real pills. Left: camera image. Middle: YOLO boxes painted with each pill type's colour. Right: masked image passed to the policy for the task "cal" (target painted blue).</em></p>

**Limitation**. I have not yet run controlled trials comparing task success with and without masking, so this section shows how the perception module works, not how much it improves sorting. The next step is to run the same layouts N times with masking and N times without, and to report the success rate of each.

### 2.8 Prescription app

The last part of the project is a web interface that I use on my phone. I photograph a prescription, and the PC reads it with OCR (Tesseract) and a parser that turns it into a table: for each pill, how many to take in the morning, at noon, in the evening and at night. Each time of day corresponds to one compartment of the organizer, marked with a symbol (morning to circle, noon to cross, evening to triangle, night to square), so the robot receives commands such as "Put the amox pill in the circle compartment."

Because the robot handles medication, the parser refuses to guess. It gives an error instead of a task in these cases: a drug name it does not recognise followed by a dosage, a known drug with no dosage, a half tablet, a frequency without times ("3x/day"), more than 4 pills of one drug at one time of day, or more pills than fit in one compartment. These rules are covered by 27 tests. The table is then shown on the phone, where I can check and correct it, and the robot only starts when I press Confirm. It then runs one rollout per pill, filling one day of the organizer. I designed the structure and the safety rules of this part, and Claude wrote the code, since it was outside the main scope of the project.

### 2.9 Problems and solutions

1. Unreadable compartment labels: the camera resolution was too low to read the text on the pill organizer so I replaced the text with symbols to make sure the robot can recognise the compartments
2. frame index error in the dataset: To avoid mistakes during data recording, I wrote a script that automatically runs every task 9 times (first dataset). Later,during post training, I hit an error about frame count mismatch. I checked the frame count mismatch for all episoded and extracted the problematic ones. The missing frames are always at the end so the inconsistency probably comes from the script encoding a video while already starting the next recording (during recording, each episode ended with the robot folded once the task was completed). There were two solutions: $(i)$ trim the video with an unofficial tool $(ii)$ re-record the problematic episodes.

For simplicity and to avoid introducing new complicated errors, I choose $(ii)$. I re-recorded the corrupted episodes with the plls in exactly the same positions, so as not to break the diversity of pill positions. I then deleted the corrupted episodes from the original dataset and merged the new episodes into it.

3. Colab time limit: During post training on the T4 GPU, my colab session disconnected because of the time limit. Upgrading the GPU allowed me to shorten the post training.

4. Noisy replay and elbow_flex tracking gap:
For the simulation, I used the SO101 XML provided by Google DeepMind. When loading the first action of episode 0 to check that joint order was correct, I noticed a noisy movement. Printing the joint calues sent to Mujoco showed that some of them were out of bounds, so I clipped them before sending them to Mujoco but the problem remained. Since Mujoco moves the joint with a PD controller (qpos = the robot's position in the simulation, ctrl = the target position), I checked for every joint whether the target was reached. Joint 2 (elbow flex) shows a gap of ~17° at the beginngin which indicated a collision between geometric parts that creates a repulsive force. Since this does not affect the purpose of the project, it is not a priority:

<p align="center">
  <img src="../assets/replay_first_frames_ep0_tracking.png" width="500">


  <img src="../assets/so101_tweaking_2_action0.gif" alt="Offset-Free Tracking Demo" width="80%">
</p>
gif: so101_tweaking_2_action0.gif

## 3. Experiments
### 3.1 Evaluation protocol
### 3.2 Folded pose

I first evaluated the policy (first configuration of the table in Section 2.5) on a task the robot had never seen, to assess its understanding but the robot did not move at all from its folded pose. I then switched to a task it had been trained on: "Put the red pill in the circle compartment.". and ran into the same problem:

<p align="center">
  <img src="../assets/lora_first_video_folded_pose.gif" width="500">
</p>
gif: 
lora_first_video_folded_pose.gif

The robot stays in its folded pose and does not move at all. 3 runs gave the same results. I first thought it was a simulation problem so I deployed the policy on my real robot:

<p align="center">
  <img src="../assets/folded_real.gif" width="500">
</p>
gif: folded_real.gif

The problem persists. As a first experiment, I compared the actions produced by the model with the human's actions. I selected 2 distinct frames of episode 0 (F150 and F625), computed the actions with the fine tuned model and compared them with the human's: both match within 2.3°:

| Joint | F150 Policy | F150 Human | Diff | F625 Policy | F625 Human | Diff |
|:------|------------:|-----------:|-----:|------------:|-----------:|-----:|
| Pan (°) | 8.85 | 8.57 | 0.28 | 25.16 | 25.36 | 0.21 |
| Lift (°) | -103.43 | -103.47 | 0.04 | 15.68 | 17.85 | 2.17 |
| Elbow (°) | 97.49 | 97.05 | 0.44 | 6.72 | 7.12 | 0.40 |
| Wrist flex (°) | 50.15 | 52.44 | 2.29 | 63.48 | 61.76 | 1.73 |
| Wrist roll (°) | -104.86 | -106.33 | 1.47 | -82.71 | -82.86 | 0.15 |
| Gripper | 0.97 | 1.16 | 0.19 | 13.10 | 13.37 | 0.27 |

Frame 625 was chosen because the arm is far from the folded pose which makes it a good comparison point.

This rule out a broken model. Analysing the dataset recordings, I then noticed that every episode I make starts and ends the robot in the folded pose, which makes it the most recorded pose in the whole dataset. I therefore made the robot start from a non folded pose by moving it slightly. For the same trained task, the robot then moved better than when trembling in the folded pose, both on the real robot and Mujoco:
 
<p align="center">
  <img src="../assets/not_folded_real_lora.gif" width="400">
  <img src="../assets/lora_first_video_not_folded_pose_gpu.gif" width="400"> 
</p>
gifs: lora_first_video_not_folded_pose_gpu.gif and not_folded_real_lora.gif

These tests show that the robot get stuck in the folded pose whereas starting from a non folded pose lets the policy produce actions. In simulation, the robot finally moves towards the pill to accomplish its task: "Put the red pill in the circle compartment.".

Now with the new dataset (TomasAnderegg/so101_pill_sorting_v3), I made sure to vary a bit the starting pose around the folded pose. This results on an improvment both on simulation and on the real hardware of this problem. Now the robot move to accomplish its task whithout lagging or getting stuck on the folded pose.

### 3.3 Visual & task understanding

Despite the fact the folded problem is fixed, the policy still struggles to grab the correct pill. After conducting 4 experiment with the task "Put the red pill in the circle compartment.", the robot grabbed the wrong pill all the time but succeed to put it on the correct compartment. This was observed during the deployment of the policy on my real hardware. Showing the robot has learned how to grab a pill and place it into the right compartment but struggles to identify the colours.


However during the deployment on simulation, the robot couldn't do either task. This is probably due to the sim-to-real gap. To improve this, a dataset on simulation will be recorded and the policy will be retrained with both data: from the teleoperation and simulation.

To assess the problem, I needed to test the policy to see if the problem was related to the task description or the visual content understanding. I took an episode, selected 2 frames from that episode where the robot sees the environment with all the pills to assess its ability to detect the correct pill colour and go for it. And another frame where the robot has grabbed the pill and it is about to choose the compartment, this allows me to assess whether the robot take into account the task description. 

<p align="center">
  <img src="../assets/idx_colour.png" width="49%">
  <img src="../assets/idx_comp.png" width="49%">
</p>

By loading the post-trained policy, extracting the state observation, task, visual observation and the correct actions produced I was able to spot the problem. Proceed to run the experiment with 3 different episodes and also by fixing the starting noise the action expert is using to only focus on those experiment and not take into account the random noise the action expert is starting with. The following figures only show for episode 150 for different frames:


Task ref: "Put the yellow pill in the cross compartment."\
Task compartment changed: "Put the yellow pill in the square compartment." 
<p align="center">
  <img src="../assets/comp_task_ref.png" width="49%">
  <img src="../assets/comp_task_comp.png" width="49%">
</p>


Task ref: "Put the yellow pill in the cross compartment."\
Task colour changed: "Put the blue pill in the cross compartment."
<p align="center">
  <img src="../assets/colour_task_ref.png" width="49%">
  <img src="../assets/colour_task_colour.png" width="49%">
</p>

If the policy understand the task and understand the colour, the beheviour should change when changing the colour or compartment. By observing the first 2 plots about the compartment changes, we clearly see that the model adjust the joint value to the new compartment compared to the reference.
Whereas for the colour, the policy does not seem to show this behaviour.

To verify this assumption, I ran different ablations as soon as the robot has a vision of all the pills at the beginning of an episode, where I tested the model by changing: 
1. Varying the noise with the state values and task unchanged: over 5 different seeds.
2. Changing the colour: "red" instead of "yellow" for episode 150
3. Changing the compartment word
4. A meaningless word of the task: "Place" instead of "Put" 
 
Beforehand, I tested the model's reproducibility by running the policy with the same image, same states, same task and same seed twice resulting in a deterministic ($\Delta = 0$) model. This allows me to avoid introducing noise to the analysis so that every difference in the ablations come from the thing I changed (seed or word), not from hidden randomness in the pipeline.

The first ablation consists of comparing the policy with 5 different seeds. This allows me to determine the variability of the policy under different noise. This corresponds to the reference that I will compare the rest of the ablation with.

The second ablation consists of swapping the colour word of the task with another. This analysis was done 5 times using 5 different seeds. Then I compared the gap between the reference curve with the colour swapped and take the maximum value. This captures whether the model reacts to the colour word. 

Similarly, the third ablation swaps the compartment word of the task by replacing "cross" with "circle". This allows me to detect if the compartment word has an impact on the policy's prediction at this early stage of the episode. 

Finally, the last one consists of swapping the verb word of the task by replacing "Put" by "Place". This ablation allows me to detect if by changing a meaningless word inside the task would affect the policy's prediction. Comparing this result and the colour swap would allow me to see if the colour word is meaningless or not.

#### Results: task-swap ablation
Results from episode 150 at the phase where the gripper is closed and empty, approaching the pills, frame 150 (t = 5.0 s), 5 seeds. Frame selected because the model is expected to take its colour decision as soon as it sees the coloured pills.

Reference prompt: *"Put the yellow pill in the cross compartment."*

| Joint | Noise (seed pairs, n=10) | Colour yellow→red (n=5) | Compartment cross→circle (n=5) | Verb Put→Place, control (n=5) |
|---|---|---|---|---|
| shoulder_pan  | 4.60 ± 1.21 | 1.09 ± 0.29 | 1.29 ± 0.13 | 0.79 ± 0.22 |
| shoulder_lift | 7.69 ± 1.62 | **17.53 ± 4.96** | 2.33 ± 1.32 | 4.19 ± 1.43 |
| elbow_flex    | 9.54 ± 2.27 | 10.09 ± 2.84 | 3.82 ± 1.05 | 2.87 ± 1.06 |
| wrist_flex    | 8.06 ± 2.14 | 6.11 ± 0.98 | 1.30 ± 0.16 | 1.33 ± 0.10 |
| wrist_roll    | 5.73 ± 1.52 | 1.44 ± 0.44 | 2.51 ± 0.77 | 1.29 ± 0.23 |
| gripper       | 0.22 ± 0.04 | 0.09 ± 0.01 | 0.12 ± 0.02 | 0.09 ± 0.01 |

*Values: maximum absolute difference over the 50-step action chunk between two predicted trajectories, mean $\pm$ std over pairs. Units: degrees (gripper: % opening). Noise column: same prompt, all 10 pairs of the 5 seeds. Word columns: one word changed, same seed (5 paired comparisons). Determinism check: repeated prediction with identical input and seed gives* $\max |\Delta| = 0$.

<p align="center">
  <img src="../assets/motion_var.png" width="90%">
</p>

The first column compares how the model varies depending on the noise for each joint value. The second column, it compared the colour swap and the reference with the same seed for all joints, similarly for the compartment swap and verb swap ("Place" instead of "Put").

The table suggests that the shoulder lift (17.53 ± 4.96), elbow flex (10.09 ± 2.84) and wrist flex (6.11 ± 0.98) joints are influenced by the colour swap. By analyzing the shoulder lift's value, we notice the interval from the colour swap does not overlap the noise one as well as the compartment and verb one. Suggesting the colour has a greater impact on the policy for this joint. Notice that for the colour swap the noise has a greater impact by looking at the standard deviation.

For elbow_flex, changing the colour word moves the joint about 3.5 times more than the meaningless verb change, with no overlap between the two ranges. However, this effect is about the same size as the variation caused by changing the random seed alone, so it cannot be separated from noise.

Similarly, for the wrist flex colour value, we notice the colour swap has more impact than the compartment and verb swap. But the colour swap values and the noise values overlap suggesting the noise is slightly larger than the colour swap values.

In conclusion, the first observation made earlier suggesting that the colour word does not influence the policy's prediction is wrong, the ablation done shows it is not ignored but its effect is comparable to the sampling noise on most joints. Also notice, this ablation was only done on episode 150, frame 150 on 5 different seeds. The results shows the arm could reach further but not that it will reach the red pill.

I created a counterfactual dataset to get a ground truth for every colour in the same scene. For each layout, I recorded 4 episodes with the same pill positions, the same start pose and the same compartment. Only the colour in the task changes. This let me check whether changing the colour word makes the policy move toward the requested pill, or whether it makes the same movement whatever the colour is.

I tested two checkpoints: one trained without the counterfactual data (full_ft_a100) and one trained with it (colour_cf_departure_mix_ft_v2). For each layout, I took one frame from the layout's first episode and gave the policy the same image, the same robot state and the same noise, changing only the colour word. The policy predicts 50 steps of movement, and I kept the arm position at step 36, using the base rotation, shoulder and elbow angles. I compared it with the positions I recorded when I actually went to each pill: the closest one, by Euclidean distance over these three joint angles, counts as the pill the policy chose. Each prediction adds +1 to the cell (colour asked, pill chosen). With 12 layouts, 4 colours and 5 noise seeds, this gives 240 predictions per checkpoint (Figure 1).

<p align="center">
  <img src="../assets/confusion_matrix_full_ft_a100_chkpt_3joints.png" width="45%">
  <img src="../assets/confusion_matrix_pill_sorting_colour_cf_departure_mix_ft_v2_chkpt_3joints.png" width="45%">
</p>
<p align="center">
  <em><b>Figure 1.</b> Colour-grounding confusion matrices (colour word asked × pill chosen, 240 predictions each), using the base rotation, shoulder and elbow angles at step 36. Chance level is 25%.
  <b>Left:</b> checkpoint trained without counterfactual data (<code>full_ft_a100</code>).
  <b>Right:</b> checkpoint trained with counterfactual data (<code>colour_cf_departure_mix_ft_v2</code>), evaluated on its own training episodes.</em>
</p>

Both checkpoints stay close to chance level (25%). In both matrices, the rows look alike: the arm goes to roughly the same place whatever colour is asked.

To check whether 30% is really above chance, I used the standard error of a proportion:

$$
\sigma = \sqrt{\frac{p\,(1-p)}{n}}
$$

with $p = 0.25$ (chance level). This formula assumes that every prediction is independent. My 240 predictions are not: they come from 48 situations (12 layouts × 4 colours), each repeated with 5 seeds on the same image. I therefore used $n = 48$ rather than $n = 240$, which gives $\sigma = 6.25\%$ (instead of $2.8\%$). The distance from chance is then

$$
z = \frac{30\% - 25\%}{6.25\%} = 0.8
$$

so the result lies well within $\pm 2\sigma$ of chance level. There is no evidence that the policy uses the colour word to choose its target, even though the counterfactual checkpoint was evaluated on episodes it was trained on.

Training on the counterfactual data did not fix this. This matches a known weakness of VLA policies: they grasp reliably but fail to select the instructed object ([Emukpere et al., 2026](https://arxiv.org/abs/2602.24143)). I therefore moved target selection out of the policy: a YOLO detector finds the requested pill and masks the others, so the policy only has to grasp.

One last hypothesis was tested. SmolVLA does not learn from whole episodes but from individual frames, sampled at random: each frame is one training example. The decision about which coloured pill to go to is made at the start of an episode, in roughly the first 90 frames (3 s), while grasping, carrying and dropping the pill take several hundred frames. Every episode has a start, but it is short compared with the rest, so only about 17% of the training examples cover the decision moment. Notice that not all of these 90 frames require the colour word because once the arm starts moving, its position already shows the direction, so the true share of decision frames is probably lower. The rest of the episode teaches the policy nothing about the colour word, because once the arm is heading toward a pill, the images and joint values are enough to finish the task. A wrong decision at the start is therefore hard to recover from: the arm keeps going toward the wrong pill.

To give this moment more weight, I oversampled it. In addition to the counterfactual episodes, I added the first 90 frames of each of them three more times, so the model sees every departure four times (the original plus 3 copies). Departure frames went from about 17% of the training examples to about 44%. This adds no new information; it only makes the training push much harder on "go in the right direction for the colour named".

This checkpoint is the one shown on the right of Figure 1, and it still stays close to chance level: even with the decision moment oversampled, the policy did not learn to follow the colour word.

#### Different post-training method 

I wanted to test whether the policy's use of the colour word could be improved by continuing post-training from the previous checkpoint with the LM part of the model unfrozen. In the expert-only run, only the action expert was trained, including the cross-attention projections through which it reads the VLM's keys and values.

For this experiment, the vision encoder was kept frozen while the LM was trained so the LM layers could adapt to the task. However, this method does not allow me to see if the language has improved the policy. Since the LM takes the vision embeddings, both kinds of information are mixed. The image tokens contain only what the frozen vision encoder extracted as well as the text embedding, meaning if colour is lost in the embedding of the vision encoder, it cannot be recovered. But if the policy still fails, it means improving the LM layers on the task's words does not change the ratio colour-noise and colour-verb. Since the vision encoder was frozen, it might be the main suspect.


#### Results: LM unfrozen

| Joint | Noise (seed pairs, n=10) | Colour yellow→red (n=5) | Compartment cross→circle (n=5) | Verb Put→Place, control (n=5) |
|---|---|---|---|---|
| shoulder_pan  | 4.25 ± 1.08 | 1.27 ± 0.23 | 1.81 ± 0.19 | 0.65 ± 0.10 |
| shoulder_lift | 6.59 ± 1.96 | **11.91 ± 3.24** | 1.43 ± 0.87 | 4.70 ± 1.37 |
| elbow_flex    | 8.35 ± 2.23 | 6.97 ± 2.29 | 2.92 ± 0.94 | 3.60 ± 1.19 |
| wrist_flex    | 7.15 ± 1.88 | 5.72 ± 0.64 | 1.14 ± 0.12 | 1.49 ± 0.13 |
| wrist_roll    | 6.14 ± 1.52 | 2.16 ± 0.99 | 2.89 ± 0.49 | 1.58 ± 0.22 |
| gripper       | 0.20 ± 0.05 | 0.11 ± 0.01 | 0.15 ± 0.02 | 0.09 ± 0.01 |

<p align="center">
  <img src="../assets/motion_var_vlm_unfrozen.png" width="90%">
</p>

The table suggests that the shoulder lift (11.91 ± 3.24), elbow flex (6.97 ± 2.29) and wrist flex (5.72 ± 0.64) joints are influenced by the colour swap. By analyzing the shoulder lift's value, we notice the interval from the colour swap does not overlap the noise one as well as the compartment and verb one. Suggesting the colour has a real impact on the policy for this joint even for this new post-training method. Notice that for the colour swap the noise has a strong impact by looking at the standard deviation.

For elbow_flex, changing the colour word moves the joint about twice as much as the meaningless verb change and more than the compartment change, although its range slightly overlaps with the verb's. However, this effect is smaller than the variation caused by changing the random seed alone, so it cannot be separated from noise.

For the wrist flex colour value, we notice the colour swap has more impact than the compartment and verb swap. But the colour swap values and the noise values overlap suggesting the noise is slightly larger than the colour swap values.

Now by comparing this method with the previous post-training method, by looking at the different analysis made for the 3 joint values, the result got slightly worse according to the table below. Concluding that this method did not help the model to understand better the colour word.

**Colour-word sensitivity relative to noise and to the control: frozen LM (`pill_sorting_expert_only_A100_big_data`) vs unfrozen LM (`pill_sorting_vlm_unfrozen_A100`), episode 150, frame 150, 5 seeds**

| Joint | colour ÷ noise (frozen) | colour ÷ noise (unfrozen) | colour ÷ verb (frozen) | colour ÷ verb (unfrozen) |
|---|---|---|---|---|
| shoulder_lift | 2.28 | 1.81 | 4.18 | 2.53 |
| elbow_flex    | 1.06 | 0.83 | 3.52 | 1.94 |
| wrist_flex    | 0.76 | 0.80 | 4.59 | 3.84 |

*Ratio of mean max-over-time |Δ| values from the two result tables. A ratio close to 1 means the colour word is hard to tell apart from seed noise (left columns) or from a meaningless rewording (right columns).*

Since I have two suspects regarding my initial problem: language or vision, the LM post-training would let the LM layers adapt how they combine the words with the image and I'd expect the model to react more to the word swap meaning a ratio that goes up. Since the results show the opposite, fine-tuning the LM did not solve the problem, the suspect might be the frozen vision encoder. 

This reasoning only holds if the cause is either the vision or the language and that there is no third cause. [Emukpere et al., 2026] also mentioned a third problem: layout shortcut where the robot has learned a shortcut according to the layout. I made sure during the recording that the pills were randomly placed. To test this directly: take a frame from the counterfactual dataset (`so101_pill_sorting_colour_cf_v2`) with a prompt asking for the red pill, apply a red-blue swap to this frame, feed it to `pill_sorting_expert_only_A100_big_data` policy with the prompt and the robot state unchanged and compare the policy's prediction for the original and the swapped image to see if the joints value change. First, the swap must have a measurable effect: the difference between the predictions for the original and the swapped image should be larger than $2\sigma$ of the seed noise. Second, to see where the arm goes, I compare the prediction with the recorded counterfactual episodes of the same layout as in Figure 1. If the vision encoder encodes colour, the prediction should be closest to the counterfactual episode of the pill now displayed as red (originally blue). If it does not, the prediction should stay closest to the counterfactual episode of the original red pill.


No further experiments were done to solve this open problem. 

As Omaisan & Mohamed [9] showed, the amount of dataset has a strong influence on the vision contribution. The more data, the more the visual information is going to be used. Whereas, less data contributes to a reduction of the vision contribution and more on the proprioception contribution.

## 4. Conclusion

Despite three experiments, the model struggles to detect the correct colour. [Emukpere et al., 2026] also mentioned this problem in their experiments. To carry on this project, as mentioned earlier, I used a YOLO detector to find the correct pill according to the task and masked the others. Since the model knows how to grasp, the YOLO model and the masking the model ready for testing and evaluating...

## References

1. https://mujoco.readthedocs.io/en/stable/python.html
2. https://github.com/google-deepmind/mujoco_menagerie/blob/main/robotstudio_so101/so101.xml
3. https://huggingface.co/docs/lerobot/en/installation
4. https://arxiv.org/abs/2506.01844
5. https://huggingface.co/docs/peft/index
6. https://huggingface.co/blog/samuellimabraz/peft-methods
7. https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/tutorial.ipynb#scrollTo=slhf39lGxvDI

8. Emukpere, D., Deffayet, R., & Renders, J.-M. (2026). *Robust Skills, Brittle Grounding: Diagnosing Restricted Generalization in Vision-Language Action Policies via Multi-Object Picking*. arXiv:2602.24143. https://arxiv.org/abs/2602.24143

9. Omaisan, A. Y. A., & Mohamed, I. S. (2025). *Towards Accessible Physical AI: LoRA-Based Fine-Tuning of VLA Models for Real-World Robot Control*. arXiv:2512.11921. https://arxiv.org/abs/2512.11921

## Appendix
### Prompt instructions
Prompt instruction for training:

Put the red pill in the circle compartment.
Put the red pill in the cross compartment.
Put the red pill in the triangle compartment.
Put the blue pill in the circle compartment.
Put the blue pill in the triangle compartment.
Put the blue pill in the square compartment.
Put the yellow pill in the cross compartment.
Put the yellow pill in the triangle compartment.
Put the yellow pill in the square compartment.
Put the green pill in the circle compartment.
Put the green pill in the cross compartment.
Put the green pill in the square compartment.

Prompt instruction for test:

Put the red pill in the square compartment.
Put the blue pill in the cross compartment.
Put the yellow pill in the circle compartment.
Put the green pill in the triangle compartment.

### Questions for myself
Q1: The scale problem. Do the numbers.

R1: I will need to measure the pill, compartment and the SO101 gripper maximum opening in mm.
The pill compartment measures: 10.8 cm de lenght, 4.5 cm de width, 1.5 cm wall height. Each compartement is separated with a distance of 2.5 cm. The pill size: 2 cm de lenght, 0.5 cm de width et 0.5 cm wall height. The max opening of the gripper: 15 cm.

Q2: The grasp. Watch yourself pick up a pill. How many fingers do you use, and how? Then compare that with a two-finger
  parallel gripper.
  → What does your retargeting turn a fingertip pinch into? Is "gripper closed" when thumb and index finger touch a good
  enough rule for a 7 mm object?

R2: Since I will use a leader arm to teleoperate and grab the pill, I won't need to worry about fingers.

Q3: The simulator. Does Mujoco or LIBERO contain a pill organizer, or anything close to one?
  → If not, what would you have to build, and how hard is it in MuJoCo with simple shapes (cylinders, a grid of boxes)? Does
  that change your answer to Q2 from last time (LIBERO vs. a simpler sim)?

R3: There is no pill organizer to the best of my knowledge. I will need to construct it. The easiest thing to do is using Mujoco and build it there. I have always wanted to try Mujoco Simulator. Hopefully it won't need to much time, I am aiming at spending no more than a day and half.

Q4: What is one episode? "Sort a whole week" means 7 days × 2–4 times × several pills: a very long horizon.
  → What's the smallest unit you'd record and evaluate? And how does the robot know what to do: one instruction per pill, or
  a whole "prescription"?

R4: Not sure how hard this project is going to be for only a week, I will keep it simple so 1 episode represents 1 pill -> right container at the right side. And also for simplicity, I will start by only a day of sorting. If I have time, I will add another day. 

Q5: Generalization with a small dataset. Say you have 3 pill types and 7 compartments.
  → How many (pill, compartment) combinations is that? Do you need to record all of them? What would it show if the robot
  succeeded on a combination it never saw during training? (This is likely your answer to Q3 from last time: the thing that
  makes a reviewer read more carefully.)

R5: According to the task description, the composition is fixed by the description during training. The idea would be to create a small dataset with different combination according to the task description: I will start by one pill, different combination then progressively scale up the number of pills up to 4 with different combinations. The idea is to use at inference the robot trained on a zero shot full new description, recognize the pull and able to place it in the right side of the box.

Imagine 3 pills colours (Red, blue, yellow) and 4 compartments (Morning, Noon, Evening and Night). I will record demos only for the train cells for example for red: Morning(train), Noon(train), Evening(train) and Night(test). During test time, I will give an instruction the robot has never seen before "put the red pill in the night compartment". This will allow me to evaluate if the robot hasn't just memorized the motion but understood red and night.