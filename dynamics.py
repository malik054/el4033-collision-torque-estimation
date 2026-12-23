"""Vertical-plane 2R rigid-body model. Angles are measured from the horizontal."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Robot:
    length1: float = 0.5
    length2: float = 0.4
    mass1: float = 2.0
    mass2: float = 1.5
    gravity: float = 9.81
    damping: float = 0.10

    @property
    def inertia_terms(self):
        center1 = self.length1 / 2
        center2 = self.length2 / 2
        inertia1 = self.mass1 * self.length1**2 / 12
        inertia2 = self.mass2 * self.length2**2 / 12
        a = (inertia1 + inertia2 + self.mass1 * center1**2
             + self.mass2 * (self.length1**2 + center2**2))
        b = self.mass2 * self.length1 * center2
        d = inertia2 + self.mass2 * center2**2
        return a, b, d

    def gravity_torque(self, q1, q2):
        upper = self.gravity * (self.mass1 * self.length1 / 2
                                + self.mass2 * self.length1) * np.cos(q1)
        lower = self.gravity * self.mass2 * self.length2 / 2 * np.cos(q1 + q2)
        return upper + lower, lower


NOMINAL = Robot()
DT = 0.001
SAMPLES = 10_000
KP = (45.0, 28.0)
KD = (9.0, 5.0)
COLUMNS = ("t", "q1", "q2", "dq1", "dq2", "tau_m1", "tau_m2",
           "tau_ext1", "tau_ext2", "collision_flag")


def simulate(seed, mass_scale=1.0, noise_scale=1.0, collision=True, torque_range=(1., 3.), duration_range=(.03, .08),
             shape="step", joint_mode="both", mass2_scale=None, damping_scale=1.):
    """Return one rollout. Sensor noise and reference are paired by seed."""
    rng = np.random.default_rng(seed)
    time = np.arange(SAMPLES) * DT
    freq = rng.uniform([0.18, 0.43], [0.38, 0.72], (2, 2))
    phases = rng.uniform(0, 2 * np.pi, (2, 2))
    amplitude = rng.uniform([0.25, 0.08], [0.52, 0.22], (2, 2))
    offsets = rng.uniform([-0.50, -0.40], [0.45, 0.65])
    omega = 2 * np.pi * freq
    angles = time[:, None, None] * omega + phases
    ref = offsets + np.sum(amplitude * np.sin(angles), axis=2)
    ref_velocity = np.sum(amplitude * omega * np.cos(angles), axis=2)
    noise = rng.normal(size=(SAMPLES, 4)) * np.array([0.001, 0.001, 0.01, 0.01])
    noise *= noise_scale
    external = np.zeros((SAMPLES, 2))
    for left, right in ((1.5, 2.5), (4.4, 5.4), (7.4, 8.4)):
        onset = round(rng.uniform(left, right) / DT)
        duration = round(rng.uniform(*duration_range) / DT)
        torque = rng.uniform(*torque_range, 2) * rng.choice([-1, 1], size=2)
        if joint_mode == "joint1":
            torque[1] = 0
        elif joint_mode == "joint2":
            torque[0] = 0
        envelope = np.ones(duration) if shape == "step" else np.sin(np.pi * (np.arange(duration)+.5)/duration)
        if collision:
            external[onset:onset + duration] = envelope[:, None] * torque

    plant = Robot(mass1=NOMINAL.mass1 * mass_scale, mass2=NOMINAL.mass2 * (mass_scale if mass2_scale is None else mass2_scale), damping=NOMINAL.damping*damping_scale)
    a, b, d = plant.inertia_terms
    gp = plant.gravity * (plant.mass1 * plant.length1 / 2 + plant.mass2 * plant.length1)
    hp = plant.gravity * plant.mass2 * plant.length2 / 2
    gn = NOMINAL.gravity * (NOMINAL.mass1 * NOMINAL.length1 / 2
                             + NOMINAL.mass2 * NOMINAL.length1)
    hn = NOMINAL.gravity * NOMINAL.mass2 * NOMINAL.length2 / 2
    q1, q2 = ref[0]
    v1, v2 = ref_velocity[0]
    data = np.empty((SAMPLES, len(COLUMNS)))
    for index, t in enumerate(time):
        qm1, qm2, vm1, vm2 = noise[index] + (q1, q2, v1, v2)
        g2_nom = hn * math.cos(qm1 + qm2)
        u1 = (KP[0] * (ref[index, 0] - qm1)
              + KD[0] * (ref_velocity[index, 0] - vm1)
              + gn * math.cos(qm1) + g2_nom)
        u2 = (KP[1] * (ref[index, 1] - qm2)
              + KD[1] * (ref_velocity[index, 1] - vm2) + g2_nom)
        ext1, ext2 = external[index]
        data[index] = t, qm1, qm2, vm1, vm2, u1, u2, ext1, ext2, bool(ext1 or ext2)

        coupling = b * math.cos(q2)
        m11, m12 = a + 2 * coupling, d + coupling
        h = b * math.sin(q2)
        g2 = hp * math.cos(q1 + q2)
        rhs1 = (u1 + ext1 + h * (2 * v1 * v2 + v2**2)
                - gp * math.cos(q1) - g2 - plant.damping * v1)
        rhs2 = u2 + ext2 - h * v1**2 - g2 - plant.damping * v2
        determinant = m11 * d - m12**2
        v1 += DT * (d * rhs1 - m12 * rhs2) / determinant
        v2 += DT * (m11 * rhs2 - m12 * rhs1) / determinant
        q1 += DT * v1
        q2 += DT * v2
    return data
