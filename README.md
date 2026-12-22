
# Sensorless Collision Torque Estimation

EL4033 Robotics — Institut Teknologi Bandung  
Academic Year 2026/2027  
Group Member : 
13223065 - Bryan R. Ryanto Purba
13223047 - Fahim Muhammad Kanigoro
13223091 - Deven Zie M. S.
13223055 - Tita Athalia Cahyadewi
13223037 - Abdurrahman Malik

## Overview

This project investigates sensorless external collision torque
estimation for a two-degree-of-freedom (2-DOF) planar robot
manipulator.

Two estimation approaches are implemented and compared:

1. Generalized Momentum Observer (GMO)
2. Neural Uncertainty Torque Estimator

The objective is to compare the accuracy, robustness, collision
detection performance, and computational requirements of classical
model-based and learning-based estimation approaches.

The neural uncertainty estimation approach is inspired by MOB-Net,
which combines momentum observers with deep learning to compensate
for model uncertainty.

## Robot Model

The robot is a fixed-base planar manipulator with two revolute joints
operating in a vertical plane.

### Nominal Parameters

| Parameter | Value |
|-----------|-------|
| Degrees of Freedom | 2 |
| First Link Length | 0.5 m |
| Second Link Length | 0.4 m |
| First Link Mass | 2.0 kg |
| Second Link Mass | 1.5 kg |
| First Link Center of Mass | 0.25 m |
| Second Link Center of Mass | 0.20 m |
| Gravity | 9.81 m/s² |
| Simulation Time Step | 0.001 s |
| Sampling Frequency | 1000 Hz |
| Trajectory Duration | 10 s |

## Methods

### Generalized Momentum Observer

The GMO estimates external joint torque using the dynamic model
of the robot and internal measurements, including joint positions,
joint velocities, and motor torques.

### Neural Uncertainty Torque Estimator

The neural estimator investigates a learning-based approach to
compensate for disturbances associated with model uncertainty,
including modeling errors and friction.

## Experimental Scenarios

The methods are evaluated under the following planned conditions:

- Nominal robot dynamics
- Mass parameter mismatch (±15%)
- Increased sensor measurement noise

## Evaluation Metrics

- Root Mean Square Error (RMSE)
- Mean Absolute Error (MAE)
- Collision Detection Latency
- False Alarm Rate
- Computational Time per Step

## Repository Structure

    el4033-collision-torque-estimation/
    ├── src/
    │   ├── params.py
    │   ├── dynamics.py
    │   ├── gen_data.py
    │   ├── gmo_observer.py
    │   ├── train_nn.py
    │   └── evaluate.py
    ├── data/
    ├── models/
    ├── results/
    │   └── figures/
    ├── docs/
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Installation

Clone the repository:

    git clone https://github.com/YOUR_USERNAME/el4033-collision-torque-estimation.git
    cd el4033-collision-torque-estimation

Create a Python virtual environment:

    python -m venv .venv

Activate the virtual environment on Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

On Linux or macOS:

    source .venv/bin/activate

Install the required dependencies:

    python -m pip install -r requirements.txt

## Usage

The following commands represent the planned execution workflow.
Confirm them against the final implementation before submission.

### 1. Generate Simulation Data

    python src/gen_data.py

### 2. Run the Generalized Momentum Observer

    python src/gmo_observer.py

### 3. Train the Neural Network

    python src/train_nn.py

### 4. Evaluate and Compare Both Methods

    python src/evaluate.py

## Results

Experimental results, evaluation metrics, and figures are stored
in the results directory.

[To be updated after the experiments are completed.]

## Contributors

| Member | Name and Student ID | Responsibility |
|--------|---------------------|----------------|
| 1 | TBD | Dynamics and Dataset Generation |
| 2 | TBD | Generalized Momentum Observer |
| 3 | TBD | Deep Learning Implementation |
| 4 | TBD | Benchmarking and Evaluation |
| 5 | TBD | Literature, Documentation, and Video |

## Report and Presentation

- Report: [Link to final report]
- Video Presentation: [YouTube URL]

## References

1. De Luca, A., and Mattone, R. (2005).
   Sensorless Robot Collision Detection and Hybrid Force/Motion
   Control. IEEE ICRA.

2. Lim, D., Kim, D., and Park, J. (2021).
   Momentum Observer-Based Collision Detection Using LSTM
   for Model Uncertainty Learning. IEEE ICRA.
   https://doi.org/10.1109/ICRA48506.2021.9561667

3. Lim, D., Kim, M.-J., Cha, J., and Park, J. (2025).
   MOB-Net: Limb-modularized Uncertainty Torque Learning of
   Humanoids for Sensorless External Torque Estimation.
   The International Journal of Robotics Research.
   https://doi.org/10.1177/02783649241260428
