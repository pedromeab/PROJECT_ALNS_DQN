from __future__ import annotations

import sys
import unittest
import logging
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alns_dqn.alns.engine import ALNS, main_alns
from alns_dqn.core.costs import CalculadorDeCustos
from alns_dqn.core.vrp_instance import VRP_instance
from alns_dqn.io.solution_reader import avaliar_solucao_referencia, ler_solucao_sol


def build_small_vrp(demandas: list[int] | None = None, capacidade: int = 10) -> VRP_instance:
    return VRP_instance(
        num_clientes=3,
        num_depositos=1,
        capacidade_veiculo=capacidade,
        posicoes_clientes=[(10.0, 0.0), (20.0, 0.0), (5.0, 0.0)],
        demandas=demandas or [1, 1, 1],
        janelas_tempo=[(0.0, 100.0), (0.0, 100.0), (0.0, 100.0)],
        tempos_servico=[0.0, 0.0, 0.0],
        posicoes_depositos=[(0.0, 0.0)],
        ids_clientes=["C1", "C2", "C3"],
        ids_depositos=["D0"],
        tempo_maximo_rota=100.0,
    )


def build_large_vrp(num_clientes: int = 260) -> VRP_instance:
    return VRP_instance(
        num_clientes=num_clientes,
        num_depositos=1,
        capacidade_veiculo=10_000,
        posicoes_clientes=[(float(i), 0.0) for i in range(num_clientes)],
        demandas=[1] * num_clientes,
        janelas_tempo=[(0.0, 10_000.0)] * num_clientes,
        tempos_servico=[0.0] * num_clientes,
        posicoes_depositos=[(0.0, 0.0)],
        ids_clientes=[f"C{i}" for i in range(num_clientes)],
        ids_depositos=["D0"],
        tempo_maximo_rota=10_000.0,
    )


class DummyRepair:
    nome = "Dummy Repair"

    def inserir(self, solucao, clientes_removidos):
        return solucao


def build_alns_shell(vrp: VRP_instance) -> ALNS:
    alns = ALNS.__new__(ALNS)
    alns.problema_vrp = vrp
    alns.calculador_de_costos = CalculadorDeCustos(vrp)
    alns.repair_ops = [DummyRepair()]
    alns.melhor_custo = float("inf")
    alns.solucao_atual = []
    alns.melhor_solucao = []
    alns.custo_ref = 1.0
    alns._local_search_decision_counter = 0
    return alns


class RobustnessTests(unittest.TestCase):
    def test_calcular_contribuicao_subtracts_replaced_edge_at_route_edges(self):
        vrp = build_small_vrp()
        calc = CalculadorDeCustos(vrp)
        rota = (0, ["C1", "C2"])

        self.assertAlmostEqual(calc.calcular_contribuicao(rota, "C3", 0), 0.0)
        self.assertAlmostEqual(calc.calcular_contribuicao(rota, "C3", 2), 0.0)
        self.assertAlmostEqual(calc.calcular_contribuicao(rota, "C3", 1), 10.0)

    def test_calcular_contribuicao_keeps_removal_gain_mode_for_existing_customer(self):
        vrp = build_small_vrp()
        calc = CalculadorDeCustos(vrp)
        rota = (0, ["C1", "C3", "C2"])

        self.assertAlmostEqual(calc.calcular_contribuicao(rota, "C3", 1), 10.0)

    def test_same_clients_rejects_duplicates_even_when_set_matches(self):
        alns = build_alns_shell(build_small_vrp())

        self.assertFalse(alns._same_clients([(0, ["C1", "C1", "C2", "C3"])]))
        self.assertTrue(alns._same_clients([(0, ["C1", "C2"]), (0, ["C3"])]))

    def test_restore_client_coverage_removes_duplicates_and_adds_viable_missing(self):
        alns = build_alns_shell(build_small_vrp())

        restored = alns._restore_client_coverage([(0, ["C1", "C1", "C2"])])
        routed = [cid for _, route in restored for cid in route]

        self.assertCountEqual(routed, ["C1", "C2", "C3"])
        self.assertEqual(len(routed), 3)

    def test_restore_client_coverage_fails_for_infeasible_singleton(self):
        alns = build_alns_shell(build_small_vrp(demandas=[1, 1, 99], capacidade=10))

        with self.assertRaisesRegex(RuntimeError, "rota unitaria viavel"):
            alns._restore_client_coverage([(0, ["C1", "C2"])])

    def test_restore_client_coverage_fails_when_existing_route_is_infeasible(self):
        alns = build_alns_shell(build_small_vrp(demandas=[7, 7, 1], capacidade=10))

        with self.assertRaisesRegex(RuntimeError, "rotas viaveis"):
            alns._restore_client_coverage([(0, ["C1", "C2"]), (0, ["C3"])])

    def test_main_alns_propagates_failures(self):
        logging.disable(logging.CRITICAL)
        try:
            with patch("alns_dqn.alns.engine.main_instance", side_effect=ValueError("boom")):
                with self.assertRaisesRegex(ValueError, "boom"):
                    main_alns(use_dqn=False, train_dqn_before_run=False)
        finally:
            logging.disable(logging.NOTSET)

    def test_large_instance_fast_mode_disables_three_opt(self):
        alns = build_alns_shell(build_large_vrp())

        self.assertFalse(alns._effective_use_3opt(True))

    def test_xl_instance_skips_local_search_for_clearly_bad_candidate(self):
        alns = build_alns_shell(build_large_vrp())
        alns.melhor_custo = 900.0

        self.assertFalse(alns._should_run_local_search(candidate_cost=1200.0, current_cost=1000.0))
        self.assertTrue(alns._should_run_local_search(candidate_cost=1000.0, current_cost=1000.0))

    def test_solution_reader_parses_routes_and_reported_cost(self):
        vrp = build_small_vrp()
        tmp = ROOT / "tests" / "_tmp_solution.sol"
        tmp.write_text("Route #1: 1 2\nRoute #2: 3\nCost 123.45\n", encoding="utf-8")
        try:
            solucao, reported_cost = ler_solucao_sol(tmp, vrp)
        finally:
            tmp.unlink(missing_ok=True)

        self.assertEqual(reported_cost, 123.45)
        self.assertEqual(solucao, [(0, ["C1", "C2"]), (0, ["C3"])])

    def test_reference_evaluation_detects_missing_duplicates_and_feasibility(self):
        vrp = build_small_vrp(demandas=[9, 9, 1], capacidade=10)
        calc = CalculadorDeCustos(vrp)

        metrics = avaliar_solucao_referencia([(0, ["C1", "C1"])], vrp, calc)

        self.assertEqual(metrics["missing_customers"], ["C2", "C3"])
        self.assertEqual(metrics["duplicate_customers"], ["C1"])
        self.assertFalse(metrics["all_routes_feasible"])

    def test_apply_initial_solution_replaces_current_best_solution(self):
        vrp = build_small_vrp()
        alns = build_alns_shell(vrp)

        alns.apply_initial_solution([(0, ["C1", "C2", "C3"])], source="test")

        self.assertEqual(alns.solucao_atual, [(0, ["C1", "C2", "C3"])])
        self.assertEqual(alns.melhor_solucao, [(0, ["C1", "C2", "C3"])])
        self.assertGreater(alns.melhor_custo, 0.0)
        self.assertEqual(alns.custo_ref, alns.melhor_custo)


if __name__ == "__main__":
    unittest.main()
