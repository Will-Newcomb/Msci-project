"""Shared pytest configuration and fixtures for the Msci-project test suite.

Adds ``Program/`` to ``sys.path`` so tests can import the existing modules
(``Config``, ``Tools.Tools``, ``MatrixVer.DLA_Cartan_Strcture``,
``MatrixVer.Simulation``) without modifying any source code or packaging.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from qiskit.quantum_info import Pauli

PROGRAM_DIR = Path(__file__).resolve().parent.parent / "Program"
if str(PROGRAM_DIR) not in sys.path:
    sys.path.insert(0, str(PROGRAM_DIR))

import Config as cfg  # noqa: E402
import MatrixVer.DLA_Cartan_Strcture as dla  # noqa: E402
import MatrixVer.Simulation as sim  # noqa: E402
import Tools.Tools as tools  # noqa: E402


def build_linear_chain_system(
    n_qubits: int,
    total_time: float = 0.4,
    seed: int = 42,
) -> dict:
    """Build the DLA, adjoint operators, and deterministic test vectors."""
    rng = np.random.default_rng(seed)
    target_coeff = rng.uniform(-1.0, 1.0, size=n_qubits - 1)
    target_coeff = target_coeff / np.linalg.norm(target_coeff)

    config = cfg.get_config(n_qubits, total_time, target_coeff)
    active_system = config.active_system

    control_labels = list(config.control_sets[active_system])
    drift_labels = list(config.drift_sets[active_system])

    control_dict = {label: Pauli(label) for label in control_labels}
    drift_dict = {label: Pauli(label) for label in drift_labels}
    control_ops = list(control_dict.values())
    drift_ops = list(drift_dict.values())

    # dla.DLA mutates its argument in place, so pass a fresh combined dict.
    full_generators = {**drift_dict, **control_dict}
    lie_algebra_dict = dla.DLA(full_generators)
    index_map, pauli_lie_array = dla.convert(lie_algebra_dict)

    adjoint_drift_matrices = sim.adjoint_matrices_creation(
        drift_ops, pauli_lie_array, index_map
    )
    adjoint_control_matrices = sim.adjoint_matrices_creation(
        control_ops, pauli_lie_array, index_map
    )
    adjoint_drift_hamiltonian = sum(adjoint_drift_matrices) * config.drift_coeff

    cartan_labels = config.cartan_sets[active_system]
    cartan_indices = np.array([index_map[label] for label in cartan_labels])

    a_init = tools.vectorMaker(
        cartan_labels,
        rng.uniform(-0.5, 0.5, size=len(cartan_labels)),
        pauli_lie_array,
        index_map,
    )
    a_target = tools.vectorMaker(
        config.target_sets[config.target],
        target_coeff,
        pauli_lie_array,
        index_map,
    )

    return {
        "n_qubits": n_qubits,
        "config": config,
        "rng": rng,
        "drift_labels": drift_labels,
        "control_labels": control_labels,
        "drift_ops": drift_ops,
        "control_ops": control_ops,
        "index_map": index_map,
        "pauli_lie_array": pauli_lie_array,
        "adjoint_drift_matrices": adjoint_drift_matrices,
        "adjoint_control_matrices": adjoint_control_matrices,
        "adjoint_drift_hamiltonian": adjoint_drift_hamiltonian,
        "cartan_indices": cartan_indices,
        "a_init": a_init,
        "a_target": a_target,
    }


@pytest.fixture(params=[2, 3, 4], ids=lambda n: f"{n}q")
def system(request: pytest.FixtureRequest) -> dict:
    """Parametrized linearSpinChain system for 2, 3, and 4 qubits."""
    return build_linear_chain_system(n_qubits=request.param)


@pytest.fixture
def small_system() -> dict:
    """Deterministic 3-qubit system for gradient and identity checks."""
    return build_linear_chain_system(n_qubits=3, total_time=0.4, seed=123)
