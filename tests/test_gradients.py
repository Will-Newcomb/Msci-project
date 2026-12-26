"""Finite-difference and mathematical checks for all optimization gradients."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import check_grad

import MatrixVer.Simulation as sim


def _central_diff_scalar(fn, x: float, eps: float = 1e-6) -> float:
    return (fn(x + eps) - fn(x - eps)) / (2.0 * eps)


def _central_diff_vec(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        step = np.zeros_like(x, dtype=float)
        step[i] = eps
        grad[i] = (fn(x + step) - fn(x - step)) / (2.0 * eps)
    return grad


def _infidelity_from_params(
    system: dict,
    pulses: np.ndarray,
    a_init: np.ndarray,
    total_time: float,
) -> float:
    dt = total_time / len(pulses)
    fwd = sim.propagate_invariant_operator_sparse(
        a_init,
        pulses,
        dt,
        system["adjoint_drift_hamiltonian"],
        system["adjoint_control_matrices"],
    )
    return sim.compute_infidelity(fwd[-1], system["a_target"])


def test_compute_infidelity_basic_identities() -> None:
    """Identical -> 0, orthogonal -> 1, opposite -> 2, and invariant to positive scaling."""
    vec = np.array([1.0, -2.0, 0.5])
    ortho = np.array([2.0, 1.0, 0.0])

    assert np.isclose(sim.compute_infidelity(vec, vec), 0.0, atol=1e-15)
    assert np.isclose(sim.compute_infidelity(3.7 * vec, 0.2 * vec), 0.0, atol=1e-15)
    assert np.isclose(sim.compute_infidelity(vec, ortho), 1.0, atol=1e-15)
    assert np.isclose(sim.compute_infidelity(vec, -vec), 2.0, atol=1e-15)


def test_initial_grad_matches_finite_difference(small_system: dict) -> None:
    """initial_grad is exact (not a Taylor approx) so it should tightly match central FD."""
    rng = small_system["rng"]
    num_bins = 8
    num_controls = len(small_system["control_ops"])
    pulses = rng.uniform(-1.0, 1.0, size=(num_bins, num_controls))
    total_time = 0.6
    dt = total_time / num_bins
    a_init = small_system["a_init"].copy()
    cartan_idx = small_system["cartan_indices"]

    fwd = sim.propagate_invariant_operator_sparse(
        a_init,
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
    )
    grad_analytic = sim.initial_grad(
        fwd[-1],
        small_system["a_target"],
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
        cartan_idx,
    )

    def objective(c_vec: np.ndarray) -> float:
        a_mod = a_init.copy()
        a_mod[cartan_idx] = c_vec
        return _infidelity_from_params(small_system, pulses, a_mod, total_time)

    grad_fd = _central_diff_vec(objective, a_init[cartan_idx], eps=1e-6)
    assert np.allclose(grad_analytic, grad_fd, rtol=1e-5, atol=1e-7)


def test_initial_grad_orthogonal_to_initial_state(small_system: dict) -> None:
    """Because infidelity is scale-invariant, a_init . grad(a_init) == 0."""
    rng = small_system["rng"]
    num_bins = 6
    num_controls = len(small_system["control_ops"])
    pulses = rng.uniform(-1.0, 1.0, size=(num_bins, num_controls))
    dt = 0.08
    a_init = small_system["a_init"]
    all_indices = np.arange(len(a_init))

    fwd = sim.propagate_invariant_operator_sparse(
        a_init,
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
    )
    full_grad = sim.initial_grad(
        fwd[-1],
        small_system["a_target"],
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
        all_indices,
    )
    assert np.isclose(np.dot(a_init, full_grad), 0.0, atol=1e-12)


def test_initial_grad_zero_vector_guard(small_system: dict) -> None:
    """Zero target or final vector safely returns a zero gradient."""
    d = len(small_system["pauli_lie_array"])
    zeros = np.zeros(d)
    pulses = np.zeros((3, len(small_system["control_ops"])))
    cartan_idx = small_system["cartan_indices"]

    g1 = sim.initial_grad(
        zeros,
        small_system["a_target"],
        pulses,
        0.05,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
        cartan_idx,
    )
    g2 = sim.initial_grad(
        small_system["a_init"],
        zeros,
        pulses,
        0.05,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
        cartan_idx,
    )
    assert np.array_equal(g1, np.zeros(len(cartan_idx)))
    assert np.array_equal(g2, np.zeros(len(cartan_idx)))


def test_total_time_grad_matches_finite_difference(small_system: dict) -> None:
    """total_time_grad is exact (K_l commutes with exp(dt K_l)) and turns off cleanly."""
    rng = small_system["rng"]
    num_bins = 10
    num_controls = len(small_system["control_ops"])
    pulses = rng.uniform(-1.0, 1.0, size=(num_bins, num_controls))
    total_time = 0.7
    dt = total_time / num_bins
    a_init = small_system["a_init"]

    fwd = sim.propagate_invariant_operator_sparse(
        a_init,
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
    )
    bwd = sim.backward_propagate_invariant_operator_sparse(
        small_system["a_target"],
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
    )

    _, time_grad_on = sim.control_time_grad(
        fwd,
        bwd,
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
        timeconfig=True,
    )
    _, time_grad_off = sim.control_time_grad(
        fwd,
        bwd,
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
        timeconfig=False,
    )

    time_grad_fd = _central_diff_scalar(
        lambda t: _infidelity_from_params(small_system, pulses, a_init, t),
        total_time,
        eps=1e-6,
    )
    assert np.isclose(time_grad_on, time_grad_fd, rtol=1e-5, atol=1e-7)
    assert time_grad_off == 0


def test_control_coeff_grad_matches_finite_difference(small_system: dict) -> None:
    """2nd-order Duhamel pulse gradient closely matches central FD for small dt."""
    rng = small_system["rng"]
    num_bins = 12
    num_controls = len(small_system["control_ops"])
    pulses = rng.uniform(-1.0, 1.0, size=(num_bins, num_controls))
    total_time = 0.12  # dt = 0.01 -> O(dt^3) truncation error is tiny
    dt = total_time / num_bins
    a_init = small_system["a_init"]

    fwd = sim.propagate_invariant_operator_sparse(
        a_init,
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
    )
    bwd = sim.backward_propagate_invariant_operator_sparse(
        small_system["a_target"],
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
    )

    grad_analytic, _ = sim.control_time_grad(
        fwd,
        bwd,
        pulses,
        dt,
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
        timeconfig=False,
    )

    def objective(flat_p: np.ndarray) -> float:
        return _infidelity_from_params(
            small_system,
            flat_p.reshape((num_bins, num_controls)),
            a_init,
            total_time,
        )

    grad_fd = _central_diff_vec(objective, pulses.ravel(), eps=1e-6).reshape(
        (num_bins, num_controls)
    )
    assert np.allclose(grad_analytic, grad_fd, rtol=1e-3, atol=5e-5)


def test_control_coeff_grad_is_second_order_accurate(small_system: dict) -> None:
    """Halving dt should shrink the per-step truncation error by ~8x (O(dt^3)).

    This confirms both the sign and the 0.5 factor of the commutator term in
    control_time_grad.
    """
    rng = small_system["rng"]
    num_bins = 4
    num_controls = len(small_system["control_ops"])
    pulses = rng.uniform(-1.0, 1.0, size=(num_bins, num_controls))
    a_init = small_system["a_init"]

    errors = []
    for dt in (0.04, 0.02):
        total_time = dt * num_bins
        fwd = sim.propagate_invariant_operator_sparse(
            a_init,
            pulses,
            dt,
            small_system["adjoint_drift_hamiltonian"],
            small_system["adjoint_control_matrices"],
        )
        bwd = sim.backward_propagate_invariant_operator_sparse(
            small_system["a_target"],
            pulses,
            dt,
            small_system["adjoint_drift_hamiltonian"],
            small_system["adjoint_control_matrices"],
        )
        grad_analytic, _ = sim.control_time_grad(
            fwd,
            bwd,
            pulses,
            dt,
            small_system["adjoint_drift_hamiltonian"],
            small_system["adjoint_control_matrices"],
            timeconfig=False,
        )
        grad_fd = _central_diff_vec(
            lambda flat_p: _infidelity_from_params(
                small_system,
                flat_p.reshape((num_bins, num_controls)),
                a_init,
                total_time,
            ),
            pulses.ravel(),
            eps=1e-6,
        ).reshape((num_bins, num_controls))
        errors.append(float(np.max(np.abs(grad_analytic - grad_fd))))

    assert errors[1] > 1e-10, "Expected measurable O(dt^3) truncation error."
    ratio = errors[0] / errors[1]
    assert ratio > 6.0, f"Expected ~8x drop (O(dt^3)) when halving dt, got {ratio:.2f}x."


def test_hinge_loss_grad_factor_matches_finite_difference() -> None:
    """hingeLossGradFactor matches d(Hingeloss)/d(infidelity) above and below target."""
    target = 1e-4
    alpha = 0.2
    evo_time = 1.3

    for inf in (2e-4, 1e-2, 0.5):
        analytic = sim.hingeLossGradFactor(inf, target)
        numeric = _central_diff_scalar(
            lambda val: sim.Hingeloss(val, target, alpha, evo_time),
            inf,
            eps=1e-7,
        )
        assert np.isclose(analytic, numeric, rtol=1e-5, atol=1e-7)

    assert sim.hingeLossGradFactor(target, target) == 0
    assert sim.hingeLossGradFactor(0.5 * target, target) == 0


@pytest.mark.parametrize(
    ("intconfig", "timeconfig"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_optimizationloop_matches_scipy_check_grad(
    small_system: dict,
    intconfig: bool,
    timeconfig: bool,
) -> None:
    """End-to-end check on optimizationloop using scipy.optimize.check_grad."""
    rng = small_system["rng"]
    num_bins = 10
    num_controls = len(small_system["control_ops"])
    pulses = rng.uniform(-0.8, 0.8, size=(num_bins, num_controls))
    a_init = small_system["a_init"]
    total_time = 0.1  # dt = 0.01 keeps 2nd-order Taylor error small
    x0 = np.concatenate([pulses.ravel(), a_init, [total_time]])

    # Choose target strictly below current infidelity so hinge loss is in its active region.
    current_inf = _infidelity_from_params(small_system, pulses, a_init, total_time)
    target = 0.2 * current_inf if current_inf > 0 else 1e-5
    alpha = 0.15

    args = (
        small_system["a_target"],
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
        num_bins,
        small_system["cartan_indices"],
        intconfig,
        timeconfig,
        target,
        alpha,
    )

    n_pulses = num_bins * num_controls
    active_indices = list(range(n_pulses))
    if intconfig:
        active_indices.extend(n_pulses + int(i) for i in small_system["cartan_indices"])
    if timeconfig:
        active_indices.append(len(x0) - 1)
    active_indices = np.array(active_indices, dtype=int)
    inactive_mask = np.ones(len(x0), dtype=bool)
    inactive_mask[active_indices] = False

    def pack_active(x_active: np.ndarray) -> np.ndarray:
        x_full = x0.copy()
        x_full[active_indices] = x_active
        return x_full

    # Restrict check_grad to active coordinates because non-Cartan init entries
    # (and disabled init/time blocks) are intentionally masked to zero.
    err = check_grad(
        lambda xa: sim.optimizationloop(pack_active(xa), *args)[0],
        lambda xa: sim.optimizationloop(pack_active(xa), *args)[1][active_indices],
        x0[active_indices],
        epsilon=1e-6,
    )
    _, grad = sim.optimizationloop(x0, *args)
    grad_norm = max(float(np.linalg.norm(grad[active_indices])), 1.0)
    assert (err / grad_norm) < 2e-3

    # Verify cached attributes updated by optimizationloop.
    assert np.array_equal(sim.optimizationloop.last_x, x0)
    assert sim.optimizationloop.final_state.shape == a_init.shape

    # Verify all masked/disabled gradient entries are exactly zero.
    assert np.all(grad[inactive_mask] == 0.0)


def test_optimizationloop_below_hinge_target_only_optimizes_time(
    small_system: dict,
) -> None:
    """When infidelity <= target and timeconfig=True, only total_time gets gradient alpha."""
    rng = small_system["rng"]
    num_bins = 4
    num_controls = len(small_system["control_ops"])
    pulses = rng.uniform(-0.5, 0.5, size=(num_bins, num_controls))
    a_init = small_system["a_init"]
    total_time = 0.4
    x0 = np.concatenate([pulses.ravel(), a_init, [total_time]])
    alpha = 0.25

    loss, grad = sim.optimizationloop(
        x0,
        small_system["a_target"],
        small_system["adjoint_drift_hamiltonian"],
        small_system["adjoint_control_matrices"],
        num_bins,
        small_system["cartan_indices"],
        True,
        True,
        2.5,  # infidelity is bounded by 2.0, so definitely <= target
        alpha,
    )
    assert np.isclose(loss, alpha * total_time, atol=1e-12)
    assert np.all(grad[:-1] == 0.0)
    assert np.isclose(grad[-1], alpha, atol=1e-12)
