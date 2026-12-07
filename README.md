# clip-drl-robot-nav

Language-conditioned quadcopter navigation in PyBullet using Deep Reinforcement Learning (PPO), CLIP embeddings, and Domain Randomization.

## Overview

This project explores training a quadcopter navigation policy conditioned on natural language instructions under randomized physical and sensing conditions. The architecture pairs a hierarchical PID flight baseline and Extended Kalman Filter (EKF) state estimation with a Gymnasium environment for RL training, domain randomization, and CLIP-based command conditioning.

## Current Status & Roadmap

- [x] **Baseline Simulation & Flight Control:** Integrated a Crazyflie-scale quadcopter model (`HoverAviary` in `gym-pybullet-drones`) in `quad_3d_sim.py` with a hierarchical 3D PID controller (`pid_hover.py` altitude PID and full 3D position/attitude PID) supporting lift, hover, and target movement.
- [x] **9-State EKF & Noisy State Estimation:** Added a 9-state Extended Kalman Filter (`ekf.py`) estimating `[px, py, pz, vx, vy, vz, phi, theta, psi]` under noisy gyro rates and noisy sensor measurements, wired into `quad_3d_sim.py`.
- [ ] **Measurement Dropout Stress Tests, Gymnasium Env & Domain Randomization:** Validate EKF under higher sensor noise, position/pose dropouts, and multi-waypoint flight; formalize the Gymnasium `reset()`/`step()` API; add domain randomization (mass, thrust/drag, initial conditions, disturbances).
- [ ] **CLIP Language Conditioning:** Encode navigation prompts into embeddings with CLIP to condition goal/directional behavior.
- [ ] **DRL Training (PPO) & Evaluation:** Train a PPO policy and benchmark it against baseline controllers across randomized seeds and prompts.

## Repository Structure

```text
clip-drl-robot-nav/
├── ekf.py            # 9-state Extended Kalman Filter for noisy state estimation
├── pid_hover.py      # Altitude PID hover baseline script
├── quad_3d_sim.py    # 3D PyBullet quadcopter simulation with 3D PID + EKF
└── README.md
```

## Setup & Usage

1. Create and activate a virtual environment, then install dependencies (`pybullet`, `gym-pybullet-drones`, `gymnasium`, `numpy`, plus `torch` / `clip` / RL libraries as later phases are added).
2. Run the standalone EKF sanity check:

```bash
python ekf.py
```

3. Run the 3D simulation with PID control and EKF state estimation from the project root:

```bash
python quad_3d_sim.py
```
