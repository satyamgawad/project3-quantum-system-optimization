"""Small, explicit calibration action menu for the simulated device."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CalibrationLevel:
    name: str
    shots: int
    correction_fraction: float


LEVELS = (
    CalibrationLevel("none", 0, 0.0),
    CalibrationLevel("quick", 32, 0.45),
    CalibrationLevel("full", 128, 0.85),
)
LEVEL_BY_NAME = {level.name: level for level in LEVELS}


def corrected_rate_estimate(noise_estimate: float, drift_estimate: float,
                            correction_fraction: float) -> float:
    return float(min(0.45, max(1e-5, noise_estimate - drift_estimate * correction_fraction)))


def simulated_residual_rate(base_noise: float, true_drift: float,
                            correction_fraction: float) -> float:
    """Hidden simulator outcome after applying the chosen synthetic calibration."""
    return float(min(0.45, max(1e-5, base_noise + true_drift * (1.0 - correction_fraction))))
