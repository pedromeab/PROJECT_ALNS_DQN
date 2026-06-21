"""Factory for destroy and repair heuristics.

Builds default operators and optionally appends an extended repair set.
"""

from __future__ import annotations

from ..config import (
    HEURISTICS_ENABLE_EXTENDED_DESTROYS,
    HEURISTICS_ENABLE_EXTENDED_REPAIRS,
)
from ..heuristics.destroy import HeuristicasDestrutivas
from ..heuristics.repair_insert import HeuristicasConstrutivas


def build_heuristics(
    vrp,
    calc,
    apoio,
    enable_extended_destroys: bool | None = None,
    enable_extended_repairs: bool | None = None,
):
    """Create configured destroy and repair heuristic lists.

    Args:
        vrp: Problem instance.
        calc: Cost calculator for the problem.
        apoio: ALNS helper object.
        enable_extended_destroys: Optional override for extended destroy operators.
            When ``None``, fallback to ``HEURISTICS_ENABLE_EXTENDED_DESTROYS``.
        enable_extended_repairs: Optional override for extended repair operators.
            When ``None``, fallback to ``HEURISTICS_ENABLE_EXTENDED_REPAIRS``.
    """
    use_extended_destroys = (
        HEURISTICS_ENABLE_EXTENDED_DESTROYS
        if enable_extended_destroys is None
        else bool(enable_extended_destroys)
    )
    use_extended_repairs = (
        HEURISTICS_ENABLE_EXTENDED_REPAIRS
        if enable_extended_repairs is None
        else bool(enable_extended_repairs)
    )

    destr = [
        HeuristicasDestrutivas(vrp, calc, apoio, "RemoÃ§Ã£o AleatÃ³ria"),
        HeuristicasDestrutivas(vrp, calc, apoio, "RemoÃ§Ã£o do Pior"),
        HeuristicasDestrutivas(vrp, calc, apoio, "RemoÃ§Ã£o do Pior Custo por Demanda"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Random Node Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Random Route Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Worst Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Greedy Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Shaw Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Cluster Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Worst-Edge Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Regret Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Time Window Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Route Length Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Geographic Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Randomized Worst Removal"),
        HeuristicasDestrutivas(vrp, calc, apoio, "Adaptive Removal"),
    ]

    if use_extended_destroys:
        extended_destroy_names = [
            "No-Op Removal",
            "Related Removal",
            "Related Demand Removal",
            "Node Neighbourhood Removal",
            "Zone Removal",
            "Pair Removal",
            "Route Neighbourhood Removal",
            "Historical Pair Removal",
            "Facility Swap Removal",
            "Related Duration Removal",
            "Greedy Route Min Removal",
            "Capacity Deviate Removal",
            "Greedy Capacity Max Removal",
            "Greedy Capacity Min Removal",
            "Historical Knowledge Removal",
            "Same Facility Removal",
            "Forbidden Random Removal",
            "Facility Close Removal",
            "Facility Open Removal",
        ]
        destr.extend(
            HeuristicasDestrutivas(vrp, calc, apoio, name)
            for name in extended_destroy_names
        )

    constr = [
        HeuristicasConstrutivas(vrp, calc, apoio, "InserÃ§Ã£o Gulosa"),
        HeuristicasConstrutivas(vrp, calc, apoio, "Cheapest Insertion"),
        HeuristicasConstrutivas(vrp, calc, apoio, "Regret-2 Insertion"),
    ]

    if use_extended_repairs:
        extended_repair_names = [
            "Random Insertion",
            "Regret-3 Insertion",
            "Regret-4 Insertion",
            "Time-Oriented Insertion",
            "Slack-Preserving Insertion",
            "Noise Cheapest Insertion",
            "Load-Balanced Insertion",
            "Relatedness Insertion",
            "Adaptive Repair Selection",
            "Deferred Queue Insertion",
        ]
        constr.extend(
            HeuristicasConstrutivas(vrp, calc, apoio, name)
            for name in extended_repair_names
        )

    return destr, constr


__all__ = ["build_heuristics"]
