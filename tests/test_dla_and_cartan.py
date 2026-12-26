"""Tests for DLA closure, ordering, indexing, and Cartan decomposition."""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import Pauli

import MatrixVer.DLA_Cartan_Strcture as dla


def test_dla_preserves_generator_order_and_is_closed(system: dict) -> None:
    """Starting operators stay at the front in order, and every commutator stays in the DLA."""
    expected_prefix = system["drift_labels"] + system["control_labels"]
    paulis = system["pauli_lie_array"]
    index_map = system["index_map"]
    labels = list(index_map.keys())

    # Insertion order preserves drift followed by control at the beginning.
    assert labels[: len(expected_prefix)] == expected_prefix
    assert len(labels) == len(set(labels)) == len(paulis)

    # Every element has normalized phase 0 and the set is closed under commutation.
    for i in range(len(paulis)):
        p_i = paulis[i]
        assert p_i.phase == 0
        for j in range(i + 1, len(paulis)):
            p_j = paulis[j]
            if not p_i.commutes(p_j):
                prod = p_i @ p_j
                prod.phase = 0
                assert prod.to_label() in index_map


def test_dla_handles_abelian_and_already_closed_sets() -> None:
    """A mutually commuting generator set should not grow under DLA closure."""
    abelian = {label: Pauli(label) for label in ("ZII", "IZI", "IIZ")}
    closed = dla.DLA(dict(abelian))
    assert list(closed.keys()) == ["ZII", "IZI", "IIZ"]


def test_convert_index_map_is_bijective_with_pauli_list(system: dict) -> None:
    """index_map[label] must index the exact matching Pauli in pauli_lie_array."""
    index_map = system["index_map"]
    paulis = system["pauli_lie_array"]

    assert sorted(index_map.values()) == list(range(len(paulis)))
    for label, idx in index_map.items():
        assert paulis[idx].to_label() == label


def test_get_structure_constant_empty_for_commuting_operator(system: dict) -> None:
    """An operator commuting with the entire DLA (e.g. identity) yields no entries."""
    identity = Pauli("I" * system["n_qubits"])
    rows, cols, vals = dla.get_structure_constant(
        identity, system["pauli_lie_array"], system["index_map"]
    )
    assert len(rows) == 0
    assert len(cols) == 0
    assert len(vals) == 0


def test_cartan_decomposition_partitions_dla_and_obeys_involution(
    system: dict,
) -> None:
    """Verify m (even Y) and k/l (odd Y) partition the DLA and obey Cartan brackets:
    [k, k] <= k, [k, m] <= m, [m, m] <= k.
    """
    index_map = system["index_map"]
    even_y, odd_y = dla.cartanDecomp(index_map)
    even_set = set(even_y)
    odd_set = set(odd_y)

    assert even_set.isdisjoint(odd_set)
    assert even_set | odd_set == set(index_map.keys())
    assert even_set and odd_set

    def _bracket_label(a_label: str, b_label: str) -> str | None:
        p_a, p_b = Pauli(a_label), Pauli(b_label)
        if p_a.commutes(p_b):
            return None
        prod = p_a @ p_b
        prod.phase = 0
        return prod.to_label()

    # [k, k] <= k (odd_y with odd_y stays in odd_y)
    for a in odd_y:
        for b in odd_y:
            out = _bracket_label(a, b)
            if out is not None:
                assert out in odd_set

    # [k, m] <= m (odd_y with even_y stays in even_y)
    for a in odd_y:
        for b in even_y:
            out = _bracket_label(a, b)
            if out is not None:
                assert out in even_set

    # [m, m] <= k (even_y with even_y lands in odd_y)
    for a in even_y:
        for b in even_y:
            out = _bracket_label(a, b)
            if out is not None:
                assert out in odd_set


def test_configured_cartan_set_is_abelian_and_in_m(system: dict) -> None:
    """The configured Cartan terms must live in m (even Y), lie in the DLA, and commute."""
    cfg = system["config"]
    cartan_labels = cfg.cartan_sets[cfg.active_system]
    even_set, _ = (set(part) for part in dla.cartanDecomp(system["index_map"]))

    for label in cartan_labels:
        assert label in system["index_map"]
        assert label in even_set

    for i, label_i in enumerate(cartan_labels):
        p_i = Pauli(label_i)
        for label_j in cartan_labels[i + 1 :]:
            assert p_i.commutes(Pauli(label_j))


def test_dla_does_not_overlap_drift_and_control_in_linear_chain(system: dict) -> None:
    """Drift and control generator labels should be distinct in linearSpinChain."""
    drift_set = set(system["drift_labels"])
    control_set = set(system["control_labels"])
    assert drift_set.isdisjoint(control_set)
