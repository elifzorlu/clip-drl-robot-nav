# clip-drl-robot-nav

Language-conditioned quadcopter navigation in PyBullet using Deep Reinforcement Learning (PPO), CLIP embeddings, and Domain Randomization.

## Overview

This project explores training a quadcopter navigation policy conditioned on natural language instructions under randomized physical and sensing conditions. The architecture pairs a hierarchical PID flight baseline with a Gymnasium environment for RL training, state estimation (EKF), domain randomization, and CLIP-based command conditioning.

## Current Status & Roadmap

- [x] **Baseline Simulation & Flight Control:** Integrated a Crazyflie-scale quadcopter model in PyBullet (`quad_3d_sim.py`) with a hierarchical 3D PID controller (`pid_hover.py`) supporting lift, hover, and target/waypoint movement.
- [ ] **Noisy State Estimation & Gymnasium Env:** Add sensor noise and an Extended Kalman Filter (EKF), formalize the Gymnasium `reset()`/`step()` API, and introduce domain randomization (e.g., mass, thrust/drag, initial conditions, disturbances).
- [ ] **CLIP Language Conditioning:** Encode navigation prompts into embeddings with CLIP to condition goal/directional behavior.
- [ ] **DRL Training (PPO) & Evaluation:** Train a PPO policy and benchmark it against baseline controllers across randomized seeds and prompts.

## Repository Structure

```text
clip-drl-robot-nav/
├── pid_hover.py      # PID control / hover baseline logic
├── quad_3d_sim.py    # 3D PyBullet quadcopter simulation runner
└── README.md
```

## Setup & Usage

1. Create and activate a virtual environment, then install dependencies (`pybullet`, `gymnasium`, `numpy`, plus `torch` / `clip` / RL libraries as later phases are added).
2. Run the current 3D simulation baseline from the project root:

```bash
python quad_3d_sim.py
```
