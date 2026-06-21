"""Constructive heuristics (repair/insert) for ALNS.

This module implements customer reinsertion strategies used after a destroy step.
All operators keep capacity and time-window feasibility checks through `ApoioALNS`.
"""

from __future__ import annotations

import copy
import math
import random
from typing import TYPE_CHECKING, Callable, Dict, List, Tuple

from ..config import (
    REPAIR_ADAPTIVE_IMBALANCE_THRESHOLD,
    REPAIR_ADAPTIVE_SPARSE_THRESHOLD,
    REPAIR_ADAPTIVE_TIGHT_RATIO_THRESHOLD,
    REPAIR_ADAPTIVE_TIGHT_WINDOW,
    REPAIR_DEFERRED_STUCK_FACTOR,
    REPAIR_LOAD_BALANCE_WEIGHT,
    REPAIR_NOISE_LEVEL,
    REPAIR_REGRET_DEFAULT_K,
    REPAIR_RELATEDNESS_DEMAND_WEIGHT,
    REPAIR_RELATEDNESS_TW_WEIGHT,
    REPAIR_SLACK_PRESERVING_WEIGHT,
    REPAIR_TIME_ORIENTED_ALPHA_COST,
    REPAIR_TIME_ORIENTED_BETA_DELAY,
    REPAIR_TIME_ORIENTED_GAMMA_WAIT,
    REPAIR_TOP_EXTRA_POSITIONS,
)
from ..core.costs import CalculadorDeCustos
from ..core.vrp_instance import VRP_instance

if TYPE_CHECKING:
    from ..alns.engine import ApoioALNS


Solution = List[Tuple[int, List[str]]]
Insertion = Tuple[float, int, int]  # (incremental_cost, route_index, position)


class HeuristicasConstrutivas:
    """Collection of repair operators used by ALNS."""

    def __init__(
        self,
        problema_vrp: VRP_instance,
        calculador_de_costos: CalculadorDeCustos,
        apoio_alns: ApoioALNS,
        nome: str,
    ) -> None:
        """Store dependencies and resolve operator by name."""
        self.problema_vrp = problema_vrp
        self.calculador_de_costos = calculador_de_costos
        self.apoio_alns = apoio_alns
        self.nome = nome

        self._operadores: Dict[str, Callable[[Solution, List[str]], Solution]] = {
            "Insercao Gulosa": self._greedy_insertion,
            "Inserção Gulosa": self._greedy_insertion,
            "InserÃ§Ã£o Gulosa": self._greedy_insertion,
            "Greedy Insertion": self._greedy_insertion,
            "R-Greedy": self._greedy_insertion,
            "Random Insertion": self._random_insertion,
            "Random Repair": self._random_insertion,
            "R-Random": self._random_insertion,
            "Cheapest Insertion": self._cheapest_insertion,
            "Deep Greedy Insertion": self._cheapest_insertion,
            "Deep Greedy Repair": self._cheapest_insertion,
            "R-GreedyDeep": self._cheapest_insertion,
            "Regret-2 Insertion": self._regret2_insertion,
            "R-Regret2": self._regret2_insertion,
            "Regret-3 Insertion": self._regret3_insertion,
            "R-Regret3": self._regret3_insertion,
            "Regret-4 Insertion": self._regret4_insertion,
            "R-Regret4": self._regret4_insertion,
            "Time-Oriented Insertion": self._time_oriented_insertion,
            "Slack-Preserving Insertion": self._slack_preserving_insertion,
            "Noise Cheapest Insertion": self._noise_cheapest_insertion,
            "Greedy Perturbation Repair": self._noise_cheapest_insertion,
            "R-GreedyNoise": self._noise_cheapest_insertion,
            "Load-Balanced Insertion": self._load_balanced_insertion,
            "Relatedness Insertion": self._relatedness_insertion,
            "Adaptive Repair Selection": self._adaptive_repair_selection,
            "Deferred Queue Insertion": self._deferred_queue_insertion,
        }

    def inserir(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Apply the selected repair operator."""
        op = self._operadores.get(self.nome)
        if op is None:
            raise ValueError(f"Heuristica '{self.nome}' nao implementada.")
        return op(solucao, clientes_removidos)

    def copiar_solucao(self, solucao: Solution) -> Solution:
        """Return a deep copy of the solution routes."""
        return [(depot, copy.deepcopy(rota)) for depot, rota in solucao]

    def _candidate_positions_for(
        self,
        rota: List[str],
        cid: str,
        depot: int,
        top_extra: int = REPAIR_TOP_EXTRA_POSITIONS,
    ) -> List[int]:
        """Build candidate insertion positions from KNN + top incremental costs."""
        base_cands = set()
        if hasattr(self.problema_vrp, "knn_sets") and cid in self.problema_vrp.knn_sets:
            neigh = self.problema_vrp.knn_sets[cid]
            for pos in range(len(rota) + 1):
                prev_id = rota[pos - 1] if pos > 0 else None
                next_id = rota[pos] if pos < len(rota) else None
                if (prev_id in neigh) or (next_id in neigh):
                    base_cands.add(pos)
        else:
            base_cands.update(range(len(rota) + 1))

        incs = []
        for pos in range(len(rota) + 1):
            inc = self.calculador_de_costos.calcular_contribuicao((depot, rota), cid, pos)
            incs.append((inc, pos))
        incs.sort(key=lambda x: x[0])
        top = {pos for _, pos in incs[: min(top_extra, len(incs))]}

        cands = sorted(base_cands.union(top))
        return cands if cands else list(range(len(rota) + 1))

    def _iter_feasible_insertions(self, solucao: Solution, cid: str):
        """Yield all feasible insertions for one customer in current solution."""
        for route_idx, (depot, rota) in enumerate(solucao):
            for pos in self._candidate_positions_for(rota, cid, depot):
                if self.apoio_alns.verifica_insercao(cid, (depot, rota), pos):
                    inc = self.calculador_de_costos.calcular_contribuicao((depot, rota), cid, pos)
                    yield (inc, route_idx, pos)

    def _best_insertion(self, solucao: Solution, cid: str) -> Insertion | None:
        """Return the cheapest feasible insertion for one customer."""
        best: Insertion | None = None
        for cand in self._iter_feasible_insertions(solucao, cid):
            if best is None or cand[0] < best[0]:
                best = cand
        return best

    def _best_k_insertions(self, solucao: Solution, cid: str, k: int) -> List[Insertion]:
        """Return up to k cheapest feasible insertions for one customer."""
        cands = list(self._iter_feasible_insertions(solucao, cid))
        cands.sort(key=lambda x: x[0])
        return cands[: max(0, k)]

    def _insert_customer(self, solucao: Solution, route_idx: int, pos: int, cid: str) -> None:
        """Insert a customer at a specific route position."""
        solucao[route_idx][1].insert(pos, cid)

    def _try_singleton_route(self, solucao: Solution, cid: str) -> bool:
        """Try creating a singleton route for customer cid."""
        depot = self.problema_vrp.selecionar_deposito_mais_proximo(cid)
        cand = (depot, [cid])
        if self.problema_vrp.verificar_viabilidade_rota(cand):
            solucao.append(cand)
            return True
        return False

    def _route_load(self, rota: List[str]) -> int:
        """Compute total demand on a route."""
        return sum(
            self.problema_vrp.demandas[self.problema_vrp.id_para_indice_clientes[cid]]
            for cid in rota
        )

    def _route_load_imbalance(self, solucao: Solution) -> float:
        """Compute normalized load spread across routes."""
        loads = [self._route_load(rota) for _, rota in solucao if rota]
        if len(loads) <= 1:
            return 0.0
        cap = max(1.0, float(self.problema_vrp.capacidade_veiculo))
        return (max(loads) - min(loads)) / cap

    def _route_min_residual_slack(self, depot: int, rota: List[str]) -> float:
        """Return minimum residual TW slack in route (larger is better)."""
        if not rota:
            return 0.0
        arr = self.problema_vrp.calcular_arrival_times_completo((depot, rota), considerar_retorno=False)
        if arr is None:
            return -float("inf")
        min_slack = float("inf")
        for cid, t_arr in zip(rota, arr):
            idx = self.problema_vrp.id_para_indice_clientes[cid]
            _, tw_end = self.problema_vrp.janelas_tempo[idx]
            min_slack = min(min_slack, tw_end - t_arr)
        return min_slack if math.isfinite(min_slack) else 0.0

    def _time_oriented_score(
        self,
        depot: int,
        rota: List[str],
        cid: str,
        pos: int,
        inc: float,
    ) -> float:
        """Compute a combined distance/time score for time-oriented insertion."""
        arrival_old = self.problema_vrp.calcular_arrival_times_completo((depot, rota), considerar_retorno=False)
        nova_rota = rota[:pos] + [cid] + rota[pos:]
        arrival_new = self.problema_vrp.calcular_arrival_times_completo((depot, nova_rota), considerar_retorno=False)
        if arrival_new is None:
            return float("inf")

        delay = 0.0
        if arrival_old is not None and pos < len(rota) and (pos + 1) < len(arrival_new):
            delay = max(0.0, arrival_new[pos + 1] - arrival_old[pos])

        if pos == 0:
            raw_arrival = float(
                self.problema_vrp.tempos_viagem[
                    depot,
                    self.problema_vrp.get_global_index_cliente(cid),
                ]
            )
        else:
            prev_cid = nova_rota[pos - 1]
            prev_idx = self.problema_vrp.id_para_indice_clientes[prev_cid]
            prev_depart = arrival_new[pos - 1] + self.problema_vrp.tempos_servico[prev_idx]
            raw_arrival = float(
                prev_depart
                + self.problema_vrp.tempos_viagem[
                    self.problema_vrp.get_global_index_cliente(prev_cid),
                    self.problema_vrp.get_global_index_cliente(cid),
                ]
            )
        wait = max(0.0, arrival_new[pos] - raw_arrival)

        return (
            REPAIR_TIME_ORIENTED_ALPHA_COST * inc
            + REPAIR_TIME_ORIENTED_BETA_DELAY * delay
            + REPAIR_TIME_ORIENTED_GAMMA_WAIT * wait
        )

    def _relatedness_to_solution(self, cid: str, solucao: Solution) -> float:
        """Lower score means customer is more related to current routed customers."""
        routed = [c for _, rota in solucao for c in rota if c != cid]
        if not routed:
            return 0.0

        idx_a = self.problema_vrp.id_para_indice_clientes[cid]
        tw_a = self.problema_vrp.janelas_tempo[idx_a]
        tw_mid_a = 0.5 * (tw_a[0] + tw_a[1])
        dem_a = self.problema_vrp.demandas[idx_a]

        best = float("inf")
        for other in routed:
            idx_b = self.problema_vrp.id_para_indice_clientes[other]
            tw_b = self.problema_vrp.janelas_tempo[idx_b]
            tw_mid_b = 0.5 * (tw_b[0] + tw_b[1])
            dem_b = self.problema_vrp.demandas[idx_b]

            dist = self.calculador_de_costos.calcular_distancia(cid, other)
            tw_delta = abs(tw_mid_a - tw_mid_b)
            dem_delta = abs(dem_a - dem_b)

            score = (
                dist
                + REPAIR_RELATEDNESS_TW_WEIGHT * tw_delta
                + REPAIR_RELATEDNESS_DEMAND_WEIGHT * dem_delta
            )
            if score < best:
                best = score

        return best if math.isfinite(best) else 0.0

    # --- Existing operators ---
    def _greedy_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Insert each removed customer at its best feasible position."""
        sol = self.copiar_solucao(solucao)

        for cid in list(clientes_removidos):
            best = self._best_insertion(sol, cid)
            if best is not None:
                _, route_idx, pos = best
                self._insert_customer(sol, route_idx, pos, cid)
            else:
                if not self._try_singleton_route(sol, cid):
                    clientes_removidos.append(cid)

        return sol

    def _random_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Insert removed customers at random feasible positions."""
        sol = self.copiar_solucao(solucao)
        pending = list(clientes_removidos)
        stuck_rounds = 0
        stuck_limit = max(1, 2 * len(pending))

        while pending and stuck_rounds < stuck_limit:
            cid = pending.pop(0)
            candidates: List[Tuple[int, int]] = []

            for route_idx, (depot, rota) in enumerate(sol):
                for pos in self._candidate_positions_for(rota, cid, depot):
                    if self.apoio_alns.verifica_insercao(cid, (depot, rota), pos):
                        candidates.append((route_idx, pos))

            if candidates:
                route_idx, pos = random.choice(candidates)
                self._insert_customer(sol, route_idx, pos, cid)
                stuck_rounds = 0
            elif self._try_singleton_route(sol, cid):
                stuck_rounds = 0
            else:
                pending.append(cid)
                stuck_rounds += 1

        return sol

    def _cheapest_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Repeatedly apply globally cheapest feasible insertion."""
        sol = self.copiar_solucao(solucao)

        stuck_rounds = 0
        while clientes_removidos and stuck_rounds < len(clientes_removidos):
            best = (float("inf"), None, None, None)  # (cost, cid, route_idx, pos)

            for cid in list(clientes_removidos):
                for inc, route_idx, pos in self._iter_feasible_insertions(sol, cid):
                    if inc < best[0]:
                        best = (inc, cid, route_idx, pos)

            if best[1] is None:
                cid = clientes_removidos.pop(0)
                if self._try_singleton_route(sol, cid):
                    stuck_rounds = 0
                else:
                    clientes_removidos.append(cid)
                    stuck_rounds += 1
            else:
                _, cid, route_idx, pos = best
                self._insert_customer(sol, route_idx, pos, cid)
                clientes_removidos.remove(cid)
                stuck_rounds = 0

        return sol

    def _regret_insertion(
        self,
        solucao: Solution,
        clientes_removidos: List[str],
        k: int = REPAIR_REGRET_DEFAULT_K,
    ) -> Solution:
        """Generic regret-k insertion with singleton fallback."""
        sol = self.copiar_solucao(solucao)

        safety_counter = 0
        while clientes_removidos and safety_counter < 3 * (len(clientes_removidos) + 1):
            safety_counter += 1

            regrets: List[Tuple[float, str]] = []
            for cid in list(clientes_removidos):
                top = self._best_k_insertions(sol, cid, max(2, k))
                if len(top) >= 2:
                    regret_idx = min(k - 1, len(top) - 1)
                    rk = top[regret_idx][0] - top[0][0]
                    regrets.append((rk, cid))

            if not regrets:
                cid = clientes_removidos.pop(0)
                if not self._try_singleton_route(sol, cid):
                    clientes_removidos.append(cid)
                continue

            _, worst = max(regrets, key=lambda x: x[0])
            best = self._best_insertion(sol, worst)
            if best is not None:
                _, route_idx, pos = best
                self._insert_customer(sol, route_idx, pos, worst)
            else:
                if not self._try_singleton_route(sol, worst):
                    clientes_removidos.append(worst)

            if worst in clientes_removidos:
                clientes_removidos.remove(worst)

        return sol

    def _regret2_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Regret-2 specialization."""
        return self._regret_insertion(solucao, clientes_removidos, k=2)

    def _regret3_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Regret-3 specialization."""
        return self._regret_insertion(solucao, clientes_removidos, k=3)

    # --- New extended operators ---
    def _regret4_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Regret-4 specialization."""
        return self._regret_insertion(solucao, clientes_removidos, k=4)

    def _time_oriented_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Choose insertion by a mixed score: cost + downstream delay + waiting."""
        sol = self.copiar_solucao(solucao)
        pending = list(clientes_removidos)
        stuck_rounds = 0

        while pending and stuck_rounds < len(pending):
            best = (float("inf"), None, None, None)  # (score, cid, route_idx, pos)

            for cid in list(pending):
                for route_idx, (depot, rota) in enumerate(sol):
                    for pos in self._candidate_positions_for(rota, cid, depot):
                        if not self.apoio_alns.verifica_insercao(cid, (depot, rota), pos):
                            continue
                        inc = self.calculador_de_costos.calcular_contribuicao((depot, rota), cid, pos)
                        score = self._time_oriented_score(depot, rota, cid, pos, inc)
                        if score < best[0]:
                            best = (score, cid, route_idx, pos)

            if best[1] is None:
                cid = pending.pop(0)
                if self._try_singleton_route(sol, cid):
                    stuck_rounds = 0
                else:
                    pending.append(cid)
                    stuck_rounds += 1
            else:
                _, cid, route_idx, pos = best
                self._insert_customer(sol, route_idx, pos, cid)
                pending.remove(cid)
                stuck_rounds = 0

        return sol

    def _slack_preserving_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Prefer insertions that keep larger residual time-window slack."""
        sol = self.copiar_solucao(solucao)
        pending = list(clientes_removidos)
        stuck_rounds = 0

        while pending and stuck_rounds < len(pending):
            best = (float("inf"), None, None, None)  # (score, cid, route_idx, pos)

            for cid in list(pending):
                for route_idx, (depot, rota) in enumerate(sol):
                    for pos in self._candidate_positions_for(rota, cid, depot):
                        if not self.apoio_alns.verifica_insercao(cid, (depot, rota), pos):
                            continue
                        inc = self.calculador_de_costos.calcular_contribuicao((depot, rota), cid, pos)
                        nova_rota = rota[:pos] + [cid] + rota[pos:]
                        min_slack = self._route_min_residual_slack(depot, nova_rota)
                        score = inc - REPAIR_SLACK_PRESERVING_WEIGHT * max(0.0, min_slack)
                        if score < best[0]:
                            best = (score, cid, route_idx, pos)

            if best[1] is None:
                cid = pending.pop(0)
                if self._try_singleton_route(sol, cid):
                    stuck_rounds = 0
                else:
                    pending.append(cid)
                    stuck_rounds += 1
            else:
                _, cid, route_idx, pos = best
                self._insert_customer(sol, route_idx, pos, cid)
                pending.remove(cid)
                stuck_rounds = 0

        return sol

    def _noise_cheapest_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Cheapest insertion with multiplicative noise for diversification."""
        sol = self.copiar_solucao(solucao)
        pending = list(clientes_removidos)
        stuck_rounds = 0

        while pending and stuck_rounds < len(pending):
            best = (float("inf"), None, None, None)  # (noisy_score, cid, route_idx, pos)

            for cid in list(pending):
                for inc, route_idx, pos in self._iter_feasible_insertions(sol, cid):
                    noise = random.uniform(-REPAIR_NOISE_LEVEL, REPAIR_NOISE_LEVEL)
                    noisy = inc * (1.0 + noise)
                    if noisy < best[0]:
                        best = (noisy, cid, route_idx, pos)

            if best[1] is None:
                cid = pending.pop(0)
                if self._try_singleton_route(sol, cid):
                    stuck_rounds = 0
                else:
                    pending.append(cid)
                    stuck_rounds += 1
            else:
                _, cid, route_idx, pos = best
                self._insert_customer(sol, route_idx, pos, cid)
                pending.remove(cid)
                stuck_rounds = 0

        return sol

    def _load_balanced_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Prefer insertions that improve route-load balance with low extra cost."""
        sol = self.copiar_solucao(solucao)
        pending = list(clientes_removidos)
        stuck_rounds = 0

        while pending and stuck_rounds < len(pending):
            loads = [self._route_load(rota) for _, rota in sol]
            total_load = sum(loads)
            best = (float("inf"), None, None, None)  # (score, cid, route_idx, pos)

            for cid in list(pending):
                idx = self.problema_vrp.id_para_indice_clientes[cid]
                demand = self.problema_vrp.demandas[idx]
                target_load = (total_load + demand) / max(1, len(sol))

                for inc, route_idx, pos in self._iter_feasible_insertions(sol, cid):
                    load_after = loads[route_idx] + demand
                    imbalance = abs(load_after - target_load) / max(
                        1.0, float(self.problema_vrp.capacidade_veiculo)
                    )
                    score = inc + REPAIR_LOAD_BALANCE_WEIGHT * imbalance
                    if score < best[0]:
                        best = (score, cid, route_idx, pos)

            if best[1] is None:
                cid = pending.pop(0)
                if self._try_singleton_route(sol, cid):
                    stuck_rounds = 0
                else:
                    pending.append(cid)
                    stuck_rounds += 1
            else:
                _, cid, route_idx, pos = best
                self._insert_customer(sol, route_idx, pos, cid)
                pending.remove(cid)
                stuck_rounds = 0

        return sol

    def _relatedness_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Insert customers in order of relatedness to current routed structure."""
        sol = self.copiar_solucao(solucao)
        pending = list(clientes_removidos)
        stuck_rounds = 0

        while pending and stuck_rounds < len(pending):
            cid = min(pending, key=lambda c: self._relatedness_to_solution(c, sol))
            best = self._best_insertion(sol, cid)

            if best is None:
                pending.remove(cid)
                if self._try_singleton_route(sol, cid):
                    stuck_rounds = 0
                else:
                    pending.append(cid)
                    stuck_rounds += 1
            else:
                _, route_idx, pos = best
                self._insert_customer(sol, route_idx, pos, cid)
                pending.remove(cid)
                stuck_rounds = 0

        return sol

    def _adaptive_repair_selection(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Dispatch to another repair heuristic based on current insertion landscape."""
        if not clientes_removidos:
            return self.copiar_solucao(solucao)

        amostra = list(clientes_removidos)[: min(20, len(clientes_removidos))]
        sparse = 0
        tight = 0
        for cid in amostra:
            if len(self._best_k_insertions(solucao, cid, 2)) <= 1:
                sparse += 1
            idx = self.problema_vrp.id_para_indice_clientes[cid]
            tw_start, tw_end = self.problema_vrp.janelas_tempo[idx]
            if (tw_end - tw_start) <= REPAIR_ADAPTIVE_TIGHT_WINDOW:
                tight += 1

        sparse_ratio = sparse / max(1, len(amostra))
        tight_ratio = tight / max(1, len(amostra))
        imbalance = self._route_load_imbalance(solucao)

        if sparse_ratio >= REPAIR_ADAPTIVE_SPARSE_THRESHOLD:
            return self._regret4_insertion(solucao, clientes_removidos)
        if tight_ratio >= REPAIR_ADAPTIVE_TIGHT_RATIO_THRESHOLD:
            return self._time_oriented_insertion(solucao, clientes_removidos)
        if imbalance >= REPAIR_ADAPTIVE_IMBALANCE_THRESHOLD:
            return self._load_balanced_insertion(solucao, clientes_removidos)
        return self._cheapest_insertion(solucao, clientes_removidos)

    def _deferred_queue_insertion(self, solucao: Solution, clientes_removidos: List[str]) -> Solution:
        """Queue-based insertion that postpones hard customers for later rounds."""
        sol = self.copiar_solucao(solucao)
        fila = list(clientes_removidos)
        if not fila:
            return sol

        stuck_limit = max(1, REPAIR_DEFERRED_STUCK_FACTOR * len(fila))
        stuck_rounds = 0

        while fila and stuck_rounds < stuck_limit:
            cid = fila.pop(0)
            best = self._best_insertion(sol, cid)

            if best is not None:
                _, route_idx, pos = best
                self._insert_customer(sol, route_idx, pos, cid)
                stuck_rounds = 0
                continue

            if self._try_singleton_route(sol, cid):
                stuck_rounds = 0
            else:
                fila.append(cid)
                stuck_rounds += 1

        return sol


__all__ = ["HeuristicasConstrutivas"]
