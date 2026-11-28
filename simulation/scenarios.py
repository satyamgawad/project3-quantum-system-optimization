"""Held-out noise and calibration-drift trajectories."""
from __future__ import annotations
import numpy as np
from system_monitor.monitor import HiddenState


def make_trajectory(scenario: str, *, windows: int, seed: int,
                    make_schedule, noise_low=0.01, noise_high=0.06,
                    unseen_rate=0.085):
    rng = np.random.default_rng(seed)
    if scenario == "stable":
        p0 = float(rng.uniform(noise_low, noise_high))
        noise = np.full(windows, p0)
        b0 = float(rng.uniform(-0.002, 0.008))
        drift = np.full(windows, b0)
    elif scenario in ("gradual", "sudden", "random"):
        project1_name = "increasing" if scenario == "gradual" else scenario
        noise = make_schedule(project1_name, windows, noise_low, noise_high,
                              seed, unseen_rate)
        if scenario == "gradual":
            drift = np.linspace(float(rng.uniform(-0.002, 0.002)),
                                float(rng.uniform(0.008, 0.015)), windows)
        elif scenario == "sudden":
            drift = np.full(windows, float(rng.uniform(-0.002, 0.002)))
            drift[windows//2:] = float(rng.uniform(0.010, 0.018))
        else:
            drift = rng.uniform(-0.003, 0.015, windows)
    elif scenario == "unseen":
        noise = make_schedule("unseen", windows, noise_low, noise_high,
                              seed, unseen_rate)
        drift = rng.uniform(-0.002, 0.015, windows)
    else:
        raise ValueError(f"unsupported scenario: {scenario}")
    return [HiddenState(float(p), float(b)) for p,b in zip(noise,drift)]
