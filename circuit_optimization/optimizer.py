"""A tiny two-qubit circuit IR with a verifiable exact cancellation pass."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Gate:
    name: str
    qubits: tuple[int, ...]


@dataclass(frozen=True)
class Circuit:
    gates: tuple[Gate, ...]
    width: int = 2

    @property
    def gate_count(self) -> int:
        return len(self.gates)

    @property
    def depth(self) -> int:
        last_layer = [-1] * self.width
        for gate in self.gates:
            layer = max(last_layer[q] for q in gate.qubits) + 1
            for q in gate.qubits:
                last_layer[q] = layer
        return max(last_layer) + 1 if self.gates else 0


@dataclass(frozen=True)
class CircuitOption:
    name: str
    circuit: Circuit
    equivalence_verified: bool
    approximation_error_bound: float


def baseline_circuit() -> Circuit:
    # The paired X and H gates are identity insertions in a short workload.
    return Circuit(tuple(map(lambda x: Gate(x[0], x[1]), [
        ("H", (0,)), ("CNOT", (0, 1)), ("X", (1,)), ("X", (1,)),
        ("H", (0,)), ("H", (0,)), ("CNOT", (0, 1)), ("X", (0,)),
        ("X", (0,)), ("H", (1,)), ("CNOT", (0, 1)),
    ])))


def exact_cancel(circuit: Circuit) -> Circuit:
    stack: list[Gate] = []
    involutory = {"H", "X", "Z", "CNOT"}
    for gate in circuit.gates:
        if stack and gate.name in involutory and stack[-1] == gate:
            stack.pop()
        else:
            stack.append(gate)
    return Circuit(tuple(stack), circuit.width)


def _gate_matrix(g: Gate) -> np.ndarray:
    i = np.eye(2, dtype=complex)
    h = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
    x = np.array([[0, 1], [1, 0]], complex)
    z = np.diag([1, -1]).astype(complex)
    if g.name == "CNOT":
        return np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], complex)
    mats = {"H": h, "X": x, "Z": z}
    m = mats[g.name]
    return np.kron(m, i) if g.qubits[0] == 0 else np.kron(i, m)


def unitary(circuit: Circuit) -> np.ndarray:
    result = np.eye(2 ** circuit.width, dtype=complex)
    for gate in circuit.gates:
        result = _gate_matrix(gate) @ result
    return result


def available_options() -> tuple[CircuitOption, ...]:
    base = baseline_circuit()
    optimized = exact_cancel(base)
    verified = bool(np.allclose(unitary(base), unitary(optimized), atol=1e-12, rtol=1e-12))
    if not verified:
        raise RuntimeError("exact cancellation failed unitary-equivalence verification")
    return (
        CircuitOption("baseline", base, True, 0.0),
        CircuitOption("exact_cancel", optimized, verified, 0.0),
    )
