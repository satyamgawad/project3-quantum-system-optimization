"""Lazy imports and syndrome-only decoding adapters for Projects 1 and 2."""
from __future__ import annotations
import sys
import importlib.util
from pathlib import Path


def load_foundations(project1_root: Path, project2_root: Path):
    p1 = str(Path(project1_root).resolve())
    p2 = str(Path(project2_root).resolve())
    for path in (p1, p2):
        if path not in sys.path:
            sys.path.insert(0, path)
    from noise_models.channels import sample_bit_flip
    from quantum_codes.repetition import decode_repetition, repetition_syndrome
    from adaptive_decoder.syndrome_decoder import PyMatchingSyndromeDecoder
    from noise_estimation.estimators import syndrome_rate_to_probability
    # Project 3 also has an ``experiments`` package. Load Project 1's schedule
    # module by file path so Python cannot accidentally resolve our package.
    schedule_path = Path(project1_root) / "experiments" / "noise_schedules.py"
    spec = importlib.util.spec_from_file_location("project1_noise_schedules", schedule_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Project 1 schedule module: {schedule_path}")
    schedule_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schedule_module)
    return {
        "sample_bit_flip": sample_bit_flip,
        "decode_repetition": decode_repetition,
        "repetition_syndrome": repetition_syndrome,
        "PyMatchingSyndromeDecoder": PyMatchingSyndromeDecoder,
        "syndrome_rate_to_probability": syndrome_rate_to_probability,
        "make_schedule": schedule_module.make_schedule,
    }


def decode_syndromes(syndromes, *, distance: int, assumed_probability: float,
                     decoder_class, decode_repetition, errors):
    """Return matching and majority logical decisions from identical samples."""
    matching = decoder_class(distance, min(0.499, max(1e-5, assumed_probability))).decode_batch(syndromes)
    matching_logical = (errors.astype("uint8") ^ matching).sum(axis=1) % 2
    majority_logical = decode_repetition(errors)
    return majority_logical.astype("uint8"), matching_logical.astype("uint8")
