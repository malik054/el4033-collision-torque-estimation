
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

