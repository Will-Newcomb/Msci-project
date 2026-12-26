"""Tests for scaling factor, eigensolver, ground-state fidelity, and evolution consistency."""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import SparsePauliOp

import MatrixVer.Simulation as sim
import Tools.Tools as tools


def test_factor_calc_exact_and_least_squares_optimal() -> None:
    target = np.array([1.0, -2.0, 3.0, -0.5])
    assert np.isclose(sim.Factorcalc(2.5 * target, target), 2.5, atol=1e-14)
    assert np.isclose(sim.Factorcalc(-0.4 * target, target), -0.4, atol=1e-14)

    noisy = 1.7 * target + np.array([0.3, -0.1, 0.2, 0.4])
    scale = sim.Factorcalc(noisy, target)
    residual = noisy - scale * target
    assert np.isclose(np.dot(residual, target), 0.0, atol=1e-14)


def test_calculate_eigenstats_dense_path_matches_numpy(small_system: dict) -> None:
    paulis = small_system["pauli_lie_array"]
    vec = small_system["a_target"]
    num = 4

    evals, evecs = sim.CalculateEigenstats(vec, paulis, num)
    full_mat = SparsePauliOp(paulis, vec).to_matrix()
    expected_evals = np.linalg.eigvalsh(full_mat)[:num]

    assert evals.shape == (num,)
    assert evecs.shape == (2 ** small_system["n_qubits"], num)
    assert np.all(np.diff(evals) >= -1e-12)
    assert np.allclose(evals, expected_evals, atol=1e-12)
    assert np.allclose(evecs.conj().T @ evecs, np.eye(num), atol=1e-12)
    assert np.allclose(full_mat @ evecs, evecs * evals, atol=1e-12)


def test_calculate_eigenstats_sparse_path_over_1024() -> None:
    """Exercise the eigsh + QR branch (dim = 2^11 = 2048 > 1024)."""
    n_qubits = 11
    pauli_strings = tools.linearTerms(n_qubits, "Z")
    # Distinct positive coeffs give non-degenerate lowest eigenvalues with large gaps.
    coeffs = np.array([1.0 + 0.25 * i for i in range(n_qubits)])
    num = 3

    evals, evecs = sim.CalculateEigenstats(coeffs, pauli_strings, num)
    e0 = -float(np.sum(coeffs))
    expected = np.array([e0, e0 + 2.0 * coeffs[0], e0 + 2.0 * coeffs[1]])

    assert evals.shape == (num,)
    assert evecs.shape == (2**n_qubits, num)
    assert np.allclose(evals, expected, atol=1e-9)
    assert np.allclose(evecs.conj().T @ evecs, np.eye(num), atol=1e-9)

    sparse_mat = SparsePauliOp(pauli_strings, coeffs).to_matrix(sparse=True)
    for i in range(num):
        residual = sparse_mat.dot(evecs[:, i]) - evals[i] * evecs[:, i]
        assert np.linalg.norm(residual) < 1e-8


def test_gsinfil_single_and_degenerate_subspaces() -> None:
    e0 = np.array([1.0, 0.0, 0.0], dtype=complex)
    e1 = np.array([0.0, 1.0, 0.0], dtype=complex)
    e2 = np.array([0.0, 0.0, 1.0], dtype=complex)

    single = e0[:, None]
    assert np.isclose(sim.GSinfil(e0, single), 0.0, atol=1e-15)
    assert np.isclose(sim.GSinfil(np.exp(1.2j) * e0, single), 0.0, atol=1e-15)
    assert np.isclose(sim.GSinfil(e1, single), 1.0, atol=1e-15)

    degen = np.column_stack([e0, e1])
    sup_in_gs = (e0 + 1j * e1) / np.sqrt(2.0)
    sup_half = (e0 + e2) / np.sqrt(2.0)
    assert np.isclose(sim.GSinfil(sup_in_gs, degen), 0.0, atol=1e-15)
    assert np.isclose(sim.GSinfil(e2, degen), 1.0, atol=1e-15)
    assert np.isclose(sim.GSinfil(sup_half, degen), 0.5, atol=1e-15)


def test_adjoint_evolution_preserves_spectrum_and_matches_schrodinger(
    small_system: dict,
) -> None:
    """Propagating I(0) -> I(T) in the adjoint picture must preserve its spectrum,
    and evolving |gs(I(0))> under -i H(t) must land inside the ground-state subspace
    of I(T) (verifies sign consistency between K and -i H).
    """
    rng = small_system["rng"]
    num_bins = 8
    num_controls = len(small_system["control_ops"])
    pulses = rng.uniform(-1.0, 1.0, size=(num_bins, num_controls))
    dt = 0.07
    paulis = small_system["pauli_lie_array"]
    a_init = small_system["a_target"]

    a_final = sim.propagate_invariant_operator_sparse(
        a_init,
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
    )[-1]

    # Spectrum must be invariant under orthogonal adjoint evolution.
    n_evals = 2 ** small_system["n_qubits"]
    evals_init, _ = sim.CalculateEigenstats(a_init, paulis, n_evals)
    evals_final, _ = sim.CalculateEigenstats(a_final, paulis, n_evals)
    assert np.allclose(evals_final, evals_init, atol=1e-10)

    # Evolving the ground state of a_init must give ground-state infidelity ~ 0 vs a_final.
    state_inf = sim.groundstateinfidelity(
        pulses,
        a_init,
        a_final,
        paulis,
        small_system["drift_ops"],
        small_system["control_ops"],
        dt,
        small_system["config"].drift_coeff,
    )
    assert np.isclose(state_inf, 0.0, atol=1e-10)
