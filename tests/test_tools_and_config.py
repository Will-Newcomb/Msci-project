"""Tests for Tools helpers and Config generation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

import Config as cfg
import Tools.Tools as tools

VALID_PAULIS = set("IXYZ")


def _assert_valid_pauli_terms(terms: list[str], n_qubits: int) -> None:
    for term in terms:
        assert len(term) == n_qubits
        assert set(term).issubset(VALID_PAULIS)


def test_linear_terms() -> None:
    terms = tools.linearTerms(4, "Z")
    assert terms == ["ZIII", "IZII", "IIZI", "IIIZ"]


def test_interaction_terms() -> None:
    terms = tools.interactionTerms(4, "X")
    assert terms == ["XXII", "IXXI", "IIXX"]


def test_cluster_triterm() -> None:
    assert tools.ClusterTriterm(4, "X", "Z") == ["XZXI", "IXZX"]
    assert tools.ClusterTriterm(2, "X", "Z") == []


def test_cluster_endterms() -> None:
    left, right = tools.clusterEndterms(4, "Z", "X")
    assert left == ["ZXII"]
    assert right == ["IIXZ"]


def test_vector_maker_maps_exact_indices(small_system: dict) -> None:
    index_map = small_system["index_map"]
    paulis = small_system["pauli_lie_array"]
    chosen = small_system["drift_labels"] + [small_system["control_labels"][0]]
    coeffs = np.array([0.25, -0.75, 1.5])

    vec = tools.vectorMaker(chosen, coeffs, paulis, index_map)
    assert vec.shape == (len(paulis),)
    assert np.issubdtype(vec.dtype, np.floating)

    for label, coeff in zip(chosen, coeffs):
        assert vec[index_map[label]] == coeff

    # All non-selected indices must remain strictly zero.
    selected_idx = {index_map[label] for label in chosen}
    for idx in range(len(paulis)):
        if idx not in selected_idx:
            assert vec[idx] == 0.0


def test_append_rows_to_csv_writes_header_once(tmp_path: Path) -> None:
    csv_path = tmp_path / "results.csv"
    fieldnames = ["run_id", "qubits", "infidelity"]

    # Empty write should be a no-op.
    tools.append_rows_to_csv(csv_path, fieldnames, [])
    assert not csv_path.exists()

    tools.append_rows_to_csv(
        csv_path,
        fieldnames,
        [{"run_id": "r1", "qubits": 4, "infidelity": 1e-3}],
    )
    tools.append_rows_to_csv(
        csv_path,
        fieldnames,
        [{"run_id": "r2", "qubits": 5, "infidelity": 2e-4}],
    )

    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))

    assert rows == [
        ["run_id", "qubits", "infidelity"],
        ["r1", "4", "0.001"],
        ["r2", "5", "0.0002"],
    ]


@pytest.mark.parametrize("n_qubits", [2, 3, 4, 6])
def test_config_linear_spin_chain_terms_are_valid(n_qubits: int) -> None:
    target_coeff = np.linspace(-0.5, 0.5, n_qubits - 1)
    c = cfg.get_config(n_qubits, 2.5, target_coeff)

    assert c.num_bins == 15 * n_qubits
    assert c.total_time == 2.5
    assert np.array_equal(c.target_coeffs["GOAL"], target_coeff)

    _assert_valid_pauli_terms(c.drift_sets["linearSpinChain"], n_qubits)
    _assert_valid_pauli_terms(c.control_sets["linearSpinChain"], n_qubits)
    _assert_valid_pauli_terms(c.cartan_sets["linearSpinChain"], n_qubits)
    _assert_valid_pauli_terms(c.target_sets["GOAL"], n_qubits)
    _assert_valid_pauli_terms(c.target_sets["GHZ"], n_qubits)
    _assert_valid_pauli_terms(c.target_sets["Cluster"], n_qubits)


@pytest.mark.parametrize("n_qubits", [4, 6])
def test_config_split_chain_even_qubits_drops_middle_bond(n_qubits: int) -> None:
    c = cfg.get_config(n_qubits, 1.0, np.ones(n_qubits - 1))
    split_drift = c.drift_sets["SplitChain"]

    assert len(split_drift) == n_qubits - 2
    _assert_valid_pauli_terms(split_drift, n_qubits)
    _assert_valid_pauli_terms(c.control_sets["SplitChain"], n_qubits)
    _assert_valid_pauli_terms(c.target_sets["SplitChain"], n_qubits)
    # The bond spanning the midpoint (n//2 - 1, n//2) should have been removed.
    mid = n_qubits // 2
    middle_bond = "I" * (mid - 1) + "XX" + "I" * (mid - 1)
    assert middle_bond not in split_drift
