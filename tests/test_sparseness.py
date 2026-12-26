"""Tests checking that adjoint operators remain genuinely sparse CSR matrices."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse

import MatrixVer.Simulation as sim
from conftest import build_linear_chain_system


def _assert_no_explicit_zeros(mat: csr_matrix) -> None:
    """Ensure CSR storage does not carry wasted explicit zero entries."""
    assert mat.nnz == int(np.count_nonzero(mat.toarray()))


def test_generator_matrices_are_csr_with_expected_shape_and_dtype(
    system: dict,
) -> None:
    """adjoint_matrices_creation returns float (d, d) CSR matrices with no explicit zeros."""
    d = len(system["pauli_lie_array"])
    for mat in system["adjoint_drift_matrices"] + system["adjoint_control_matrices"]:
        assert isinstance(mat, csr_matrix)
        assert issparse(mat)
        assert mat.shape == (d, d)
        assert np.issubdtype(mat.dtype, np.floating)
        _assert_no_explicit_zeros(mat)


def test_generator_matrices_have_at_most_one_nonzero_per_row_and_col(
    system: dict,
) -> None:
    """Multiplying a Pauli basis element by P_a maps to at most one other basis element."""
    for mat in system["adjoint_drift_matrices"] + system["adjoint_control_matrices"]:
        # CSR row counts via indptr differences.
        row_nnz = np.diff(mat.indptr)
        assert np.all(row_nnz <= 1)

        # CSC column counts via indptr differences.
        col_nnz = np.diff(mat.tocsc().indptr)
        assert np.all(col_nnz <= 1)


def test_generator_density_bounded_by_one_over_d(system: dict) -> None:
    """With <= 1 nonzero per row, matrix density cannot exceed 1 / d."""
    d = len(system["pauli_lie_array"])
    for mat in system["adjoint_drift_matrices"] + system["adjoint_control_matrices"]:
        density = mat.nnz / (d * d)
        assert density <= (1.0 / d) + 1e-15
        assert density < 1.0


def test_drift_and_combined_hamiltonians_stay_sparse(system: dict) -> None:
    """Summing drift and control adjoint matrices preserves sparsity and nnz bounds."""
    d = len(system["pauli_lie_array"])
    n_drift = len(system["adjoint_drift_matrices"])
    n_ctrl = len(system["adjoint_control_matrices"])

    k_drift = system["adjoint_drift_hamiltonian"]
    assert issparse(k_drift)
    assert k_drift.shape == (d, d)
    assert np.all(np.diff(k_drift.indptr) <= n_drift)
    assert (k_drift.nnz / (d * d)) <= (n_drift / d) + 1e-15
    _assert_no_explicit_zeros(k_drift)

    # Use strictly nonzero coefficients so no accidental cancellations create explicit zeros.
    coeffs = system["rng"].uniform(0.2, 1.5, size=n_ctrl)
    k_ctrl = sim.adjoint_control_hamiltonian_creation(
        system["adjoint_control_matrices"], coeffs
    )
    assert issparse(k_ctrl)
    assert k_ctrl.shape == (d, d)
    assert np.all(np.diff(k_ctrl.indptr) <= n_ctrl)
    assert (k_ctrl.nnz / (d * d)) <= (n_ctrl / d) + 1e-15
    _assert_no_explicit_zeros(k_ctrl)

    k_total = k_drift + k_ctrl
    assert issparse(k_total)
    assert k_total.shape == (d, d)
    assert np.all(np.diff(k_total.indptr) <= n_drift + n_ctrl)
    assert (k_total.nnz / (d * d)) <= ((n_drift + n_ctrl) / d) + 1e-15


@pytest.mark.parametrize("zero_index", [0, 2])
def test_control_hamiltonian_remains_sparse_with_zero_coeffs(
    small_system: dict,
    zero_index: int,
) -> None:
    """Setting individual control pulses to zero still returns a sparse matrix."""
    n_ctrl = len(small_system["adjoint_control_matrices"])
    coeffs = np.ones(n_ctrl)
    coeffs[zero_index] = 0.0

    k_ctrl = sim.adjoint_control_hamiltonian_creation(
        small_system["adjoint_control_matrices"], coeffs
    )
    assert issparse(k_ctrl)
    assert np.count_nonzero(k_ctrl.toarray()) <= (n_ctrl - 1) * k_ctrl.shape[0]


def test_sparsity_improves_with_system_size() -> None:
    """Generator and combined Hamiltonian densities strictly decrease as n_qubits grows."""
    max_gen_densities = []
    combined_densities = []
    for n_qubits in (3, 4, 5):
        sys_data = build_linear_chain_system(n_qubits=n_qubits, seed=5)
        d = len(sys_data["pauli_lie_array"])
        gen_densities = [
            mat.nnz / (d * d)
            for mat in sys_data["adjoint_drift_matrices"]
            + sys_data["adjoint_control_matrices"]
        ]
        max_gen_densities.append(max(gen_densities))

        coeffs = sys_data["rng"].uniform(0.3, 1.2, size=len(sys_data["control_ops"]))
        k_ctrl = sim.adjoint_control_hamiltonian_creation(
            sys_data["adjoint_control_matrices"], coeffs
        )
        k_total = sys_data["adjoint_drift_hamiltonian"] + k_ctrl
        combined_densities.append(k_total.nnz / (d * d))

    assert max_gen_densities[0] > max_gen_densities[1] > max_gen_densities[2]
    assert combined_densities[0] > combined_densities[1] > combined_densities[2]
