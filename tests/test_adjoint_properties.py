"""Tests for adjoint representation antisymmetry, normalization, and algebra."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

import MatrixVer.DLA_Cartan_Strcture as dla
import MatrixVer.Simulation as sim
from conftest import build_linear_chain_system


def _all_generator_matrices(system: dict) -> list:
    return system["adjoint_drift_matrices"] + system["adjoint_control_matrices"]


def test_adjoint_matrices_are_real_and_finite(system: dict) -> None:
    """Every generator K matrix and combined Hamiltonian is real and finite."""
    for mat in _all_generator_matrices(system):
        assert np.issubdtype(mat.dtype, np.floating)
        assert np.all(np.isfinite(mat.data))

    coeffs = system["rng"].uniform(-1.5, 1.5, size=len(system["control_ops"]))
    k_ctrl = sim.adjoint_control_hamiltonian_creation(
        system["adjoint_control_matrices"], coeffs
    )
    k_total = system["adjoint_drift_hamiltonian"] + k_ctrl
    assert np.issubdtype(k_total.dtype, np.floating)
    assert np.all(np.isfinite(k_total.data))


def test_adjoint_matrices_are_antisymmetric(system: dict) -> None:
    """Every generator K, drift sum, and combined K(t) satisfies K^T = -K."""
    for mat in _all_generator_matrices(system):
        diff = (mat + mat.T).toarray()
        assert np.allclose(diff, 0.0, atol=1e-12)
        assert np.allclose(mat.diagonal(), 0.0, atol=1e-12)

    k_drift = system["adjoint_drift_hamiltonian"]
    assert np.allclose((k_drift + k_drift.T).toarray(), 0.0, atol=1e-12)

    coeffs = system["rng"].uniform(-2.0, 2.0, size=len(system["control_ops"]))
    k_ctrl = sim.adjoint_control_hamiltonian_creation(
        system["adjoint_control_matrices"], coeffs
    )
    k_total = k_drift + k_ctrl
    assert np.allclose((k_total + k_total.T).toarray(), 0.0, atol=1e-12)
    assert np.allclose(k_total.diagonal(), 0.0, atol=1e-12)


def test_adjoint_normalization_entry_magnitudes_and_frobenius_norm(
    system: dict,
) -> None:
    """For Pauli basis operators, -i[P_a, P_j] = +-2 P_i so |K_{i,j}| = 2 and ||K||_F^2 = 4*nnz."""
    for mat in _all_generator_matrices(system):
        assert mat.nnz > 0, "Expected non-trivial generator in connected spin chain."
        # Nonzero structure-constant magnitudes must all be exactly 2.0.
        nonzero_vals = mat.data[mat.data != 0.0]
        assert np.allclose(np.abs(nonzero_vals), 2.0, atol=1e-12)

        # Frobenius norm squared = sum_{i,j} K_{i,j}^2 = 4 * count(nonzero).
        frob_sq = float(np.sum(nonzero_vals**2))
        assert np.isclose(frob_sq, 4.0 * nonzero_vals.size, atol=1e-12)

        # Verify against dense Gram matrix trace Tr(K^T K) = ||K||_F^2.
        dense = mat.toarray()
        assert np.isclose(np.trace(dense.T @ dense), 4.0 * nonzero_vals.size, atol=1e-12)


def test_adjoint_basis_normalization_is_orthonormal_and_closed(system: dict) -> None:
    """Each DLA basis Pauli satisfies Tr(P_i P_j) / 2^n = delta_{ij} and commutes into the span."""
    paulis = system["pauli_lie_array"]
    index_map = system["index_map"]
    assert len(paulis) == len(index_map)

    if system["n_qubits"] > 3:
        # Keep explicit matrix traces fast by checking structural closure only for n >= 4.
        for op in system["drift_ops"] + system["control_ops"]:
            rows, cols, vals = dla.get_structure_constant(op, paulis, index_map)
            assert len(rows) == len(cols) == len(vals)
            assert np.allclose(np.abs(vals), 2.0, atol=1e-12)
        return

    dim = 2 ** system["n_qubits"]
    mats = [p.to_matrix() for p in paulis]
    for i, m_i in enumerate(mats):
        for j, m_j in enumerate(mats):
            hs_inner = np.trace(m_i.conj().T @ m_j) / dim
            expected = 1.0 if i == j else 0.0
            assert np.isclose(hs_inner, expected, atol=1e-12)


@pytest.mark.parametrize("n_qubits", [2, 3])
def test_adjoint_matches_dense_commutator_projection(n_qubits: int) -> None:
    """Cross-check K^{(a)}_{i,j} against Tr(P_i * (-i[P_a, P_j])) / 2^n."""
    sys_data = build_linear_chain_system(n_qubits=n_qubits, seed=7)
    paulis = sys_data["pauli_lie_array"]
    d = len(paulis)
    dim = 2**n_qubits
    basis_mats = [p.to_matrix() for p in paulis]

    ops = sys_data["drift_ops"] + sys_data["control_ops"]
    k_mats = _all_generator_matrices(sys_data)

    for op, k_sparse in zip(ops, k_mats):
        h_mat = op.to_matrix()
        k_expected = np.zeros((d, d), dtype=float)
        for j, p_j in enumerate(basis_mats):
            comm = -1j * (h_mat @ p_j - p_j @ h_mat)
            for i, p_i in enumerate(basis_mats):
                coeff = np.trace(p_i @ comm) / dim
                assert np.isclose(coeff.imag, 0.0, atol=1e-12)
                k_expected[i, j] = coeff.real

        assert np.allclose(k_sparse.toarray(), k_expected, atol=1e-12)


def test_adjoint_action_matches_heisenberg_eom() -> None:
    """Check K(t) @ a matches the Pauli coefficients of -i[H(t), A]."""
    sys_data = build_linear_chain_system(n_qubits=3, seed=99)
    rng = sys_data["rng"]
    paulis = sys_data["pauli_lie_array"]
    d = len(paulis)

    a_vec = rng.uniform(-1.0, 1.0, size=d)
    ctrl_coeffs = rng.uniform(-1.0, 1.0, size=len(sys_data["control_ops"]))
    drift_coeff = sys_data["config"].drift_coeff

    k_ctrl = sim.adjoint_control_hamiltonian_creation(
        sys_data["adjoint_control_matrices"], ctrl_coeffs
    )
    k_total = sys_data["adjoint_drift_hamiltonian"] + k_ctrl
    da_dt = k_total @ a_vec

    h_op = SparsePauliOp(
        sys_data["drift_labels"] + sys_data["control_labels"],
        coeffs=[drift_coeff] * len(sys_data["drift_labels"]) + ctrl_coeffs.tolist(),
    ).to_matrix()
    a_op = SparsePauliOp(paulis, coeffs=a_vec).to_matrix()
    da_dt_op = -1j * (h_op @ a_op - a_op @ h_op)

    dim = 2 ** sys_data["n_qubits"]
    expected = np.array(
        [(np.trace(p.to_matrix() @ da_dt_op) / dim).real for p in paulis]
    )
    assert np.allclose(da_dt, expected, atol=1e-12)


def test_adjoint_satisfies_lie_bracket_homomorphism() -> None:
    """Verify [K^{(a)}, K^{(b)}] = sum_c K^{(a)}_{c,b} K^{(c)} (Jacobi identity)."""
    sys_data = build_linear_chain_system(n_qubits=3, seed=11)
    paulis = sys_data["pauli_lie_array"]
    index_map = sys_data["index_map"]

    # Build K for every element in the DLA so any commutator output is available.
    all_ops = [paulis[i] for i in range(len(paulis))]
    all_k = sim.adjoint_matrices_creation(all_ops, paulis, index_map)

    gen_indices = [
        index_map[label]
        for label in sys_data["drift_labels"] + sys_data["control_labels"]
    ]
    for a_idx in gen_indices:
        k_a = all_k[a_idx].toarray()
        for b_idx in gen_indices:
            k_b = all_k[b_idx].toarray()
            lhs = k_a @ k_b - k_b @ k_a
            rhs = np.zeros_like(lhs)
            col = k_a[:, b_idx]
            for c_idx in np.flatnonzero(col):
                rhs += col[c_idx] * all_k[c_idx].toarray()
            assert np.allclose(lhs, rhs, atol=1e-12)


def test_propagation_preserves_norm_and_is_reversible(small_system: dict) -> None:
    """Antisymmetric K generates orthogonal evolution exp(dt K) in SO(d)."""
    rng = small_system["rng"]
    num_bins = 10
    num_controls = len(small_system["control_ops"])
    pulses = rng.uniform(-1.5, 1.5, size=(num_bins, num_controls))
    dt = 0.08
    a_init = small_system["a_init"]
    init_norm = np.linalg.norm(a_init)

    fwd = sim.propagate_invariant_operator_sparse(
        a_init,
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
    )
    assert len(fwd) == num_bins + 1
    for state in fwd:
        assert np.isclose(np.linalg.norm(state), init_norm, atol=1e-12)

    bwd = sim.backward_propagate_invariant_operator_sparse(
        fwd[-1],
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
    )
    assert len(bwd) == num_bins + 1
    assert np.allclose(bwd[0], a_init, atol=1e-12)
    for f_state, b_state in zip(fwd, bwd):
        assert np.allclose(f_state, b_state, atol=1e-12)
