"""Heurísticas destrutivas (remove) para ALNS.

Implementa múltiplas estratégias de remoção de clientes/rotas para diversificação da
busca entre iterações."""

from __future__ import annotations

import copy
import itertools
import random

import numpy as np
from sklearn.cluster import KMeans

from ..config import (
    DESTROY_FACILITY_CLOSE_REMOVE_ALL,
    DESTROY_FORBIDDEN_RANDOM_MIN_ITERS,
    DESTROY_RANDOMIZED_WORST_TOP_K,
    SEED,
)
class HeuristicasDestrutivas:
    """Catalogo de operadores de remocao usados pelo ALNS.

    Cada instancia representa um operador nomeado. O metodo ``destruir`` despacha
    para a estrategia correspondente e devolve uma solucao parcial mais a lista
    de clientes removidos para posterior reinsercao.
    """

    def __init__(self, problema_vrp, calculador_de_costos, apoio_alns, nome: str):
        """Seleciona e prepara uma heuristica destrutiva pelo nome configurado."""
        self._operadores = {
            # Existing operators
            "RemoÃ§Ã£o AleatÃ³ria":                 self._random_node_removal,
            "Random Node Removal":               self._random_node_removal,
            "RemoÃ§Ã£o do Pior":                   self._worst_cost_removal,
            "Worst Removal":                     self._worst_route_removal,
            "RemoÃ§Ã£o do Pior Custo por Demanda": self._worst_cost_per_demand_removal,
            "Random Route Removal":              self._random_route_removal,
            "Greedy Removal":                    self._greedy_sequential_removal,
            "Shaw Removal":                      self._shaw_removal,
            "Cluster Removal":                   self._cluster_removal,
            "Worst-Edge Removal":                self._worst_edge_removal,
            "Regret Removal":                    self._regret_removal,
            "Time Window Removal":               self._time_window_removal,
            "Route Length Removal":              self._route_length_removal,
            "Geographic Removal":                self._geographic_removal,
            "Randomized Worst Removal":          self._randomized_worst_removal,
            "Adaptive Removal":                  self._adaptive_removal,
            # New operators requested by user
            "No-Op Removal":                     self._noop_destroy,
            "D-NoOp":                            self._noop_destroy,
            "Related Removal":                   self._related_removal,
            "D-Related":                         self._related_removal,
            "Related Demand Removal":            self._related_demand_removal,
            "D-RelatedDemand":                   self._related_demand_removal,
            "Node Neighbourhood Removal":        self._node_neighbourhood_removal,
            "D-NodeNeighbour":                   self._node_neighbourhood_removal,
            "Zone Removal":                      self._zone_removal,
            "D-Zones":                           self._zone_removal,
            "Pair Removal":                      self._pair_removal,
            "D-Pair":                            self._pair_removal,
            "Route Neighbourhood Removal":       self._route_neighbourhood_removal,
            "D-RouteNeighbour":                  self._route_neighbourhood_removal,
            "Historical Pair Removal":           self._historical_pair_removal,
            "D-HistoricalPair":                  self._historical_pair_removal,
            "Facility Swap Removal":             self._facility_swap_removal,
            "D-FacilitySwap":                    self._facility_swap_removal,
            "Related Duration Removal":          self._related_duration_removal,
            "D-RelatedDuration":                 self._related_duration_removal,
            "Greedy Route Min Removal":          self._greedy_route_min_removal,
            "D-MinRoute":                        self._greedy_route_min_removal,
            "Capacity Deviate Removal":          self._capacity_deviate_removal,
            "D-CapacityDeviate":                 self._capacity_deviate_removal,
            "Greedy Capacity Max Removal":       self._greedy_capacity_max_removal,
            "D-MaxCapacityRoute":                self._greedy_capacity_max_removal,
            "Greedy Capacity Min Removal":       self._greedy_capacity_min_removal,
            "D-MinCapacityRoute":                self._greedy_capacity_min_removal,
            "Historical Knowledge Removal":      self._historical_knowledge_removal,
            "D-HistKnowledge":                   self._historical_knowledge_removal,
            "Same Facility Removal":             self._same_facility_removal,
            "D-SameFacility":                    self._same_facility_removal,
            "Forbidden Random Removal":          self._forbidden_random_removal,
            "D-ForbiddenRandom":                 self._forbidden_random_removal,
            "Facility Close Removal":            self._facility_close_removal,
            "D-FacilityClose":                   self._facility_close_removal,
            "Facility Open Removal":             self._facility_open_removal,
            "D-FacilityOpen":                    self._facility_open_removal,
        }

        self.problema_vrp = problema_vrp
        self.calculador_de_costos = calculador_de_costos
        self.apoio_alns = apoio_alns
        self.nome = nome
        self._same_route_frequency = {}
        self._smallest_removal_gain = {}
        self._non_removal_count = {}
        self._historical_first_iteration = True


    def copiar_solucao(self, solucao):
        """Cria uma copia profunda das listas de clientes de cada rota."""
        return [(d, copy.deepcopy(r)) for d, r in solucao]

    def destruir(self, solucao, gamma):
        """Aplica o operador destrutivo escolhido e retorna solucao parcial e removidos."""
        op = self._operadores.get(self.nome)
        if op is None:
            raise ValueError(f"HeurÃ­stica '{self.nome}' nÃ£o implementada.")
        return op(solucao, gamma)

    def _all_customers(self, solucao):
        """Retorna todos os clientes presentes na solução."""
        return [cid for _, rota in solucao for cid in rota]

    def _effective_q(self, solucao, gamma):
        """Calcula quantidade de remoções limitada pelo total de clientes disponíveis."""
        return max(0, min(int(gamma), len(self._all_customers(solucao))))

    def _remove_customer_ids(self, solucao, customer_ids):
        """Remove clientes por id (uma vez cada) e devolve os efetivamente removidos."""
        pedidos = list(dict.fromkeys(customer_ids))
        pendentes = set(pedidos)
        removidos = []

        for _, rota in solucao:
            nova_rota = []
            for cid in rota:
                if cid in pendentes:
                    removidos.append(cid)
                    pendentes.remove(cid)
                else:
                    nova_rota.append(cid)
            rota[:] = nova_rota
            if not pendentes:
                break

        return removidos

    def _route_load(self, rota):
        """Retorna carga total de uma rota."""
        return sum(
            self.problema_vrp.demandas[self.problema_vrp.id_para_indice_clientes[cid]]
            for cid in rota
        )

    def _removal_gain(self, depot, rota, pos):
        """Calcula ganho de remoção de um cliente da rota (redução de distância)."""
        cid = rota[pos]
        prev_id = rota[pos - 1] if pos > 0 else None
        next_id = rota[pos + 1] if pos < len(rota) - 1 else None
        custo_antes = (
            self.calculador_de_costos.calcular_distancia(prev_id, cid, depot=depot)
            + self.calculador_de_costos.calcular_distancia(cid, next_id, depot=depot)
        )
        custo_depois = self.calculador_de_costos.calcular_distancia(prev_id, next_id, depot=depot)
        return float(custo_antes - custo_depois)

    def _compute_removal_gains(self, solucao):
        """Monta dicionário cliente -> ganho de remoção para a solução atual."""
        ganhos = {}
        for depot, rota in solucao:
            for pos, cid in enumerate(rota):
                ganhos[cid] = self._removal_gain(depot, rota, pos)
        return ganhos

    def _remove_from_ranked_routes(self, solucao, ranked_route_indices, q):
        """Remove clientes de rotas ranqueadas, priorizando maior ganho local."""
        removidos = []
        for i in ranked_route_indices:
            if len(removidos) >= q:
                break
            depot, rota = solucao[i]
            while rota and len(removidos) < q:
                best_pos = max(range(len(rota)), key=lambda p: self._removal_gain(depot, rota, p))
                removidos.append(rota.pop(best_pos))

        if len(removidos) < q:
            restantes = [cid for cid in self._all_customers(solucao) if cid not in removidos]
            extra = min(q - len(removidos), len(restantes))
            if extra > 0:
                removidos.extend(self._remove_customer_ids(solucao, random.sample(restantes, extra)))

        return removidos

    # --- remoÃ§Ã£o aleatÃ³ria de Î³ nÃ³s ---
    def _random_node_removal(self, solucao, gamma):
        """Remove aleatoriamente ate ``gamma`` clientes de quaisquer rotas."""
        sol = self.copiar_solucao(solucao)
        removidos = []
        indices = [(i, j) for i, (_, r) in enumerate(sol) for j in range(len(r))]
        gamma = min(gamma, len(indices))
        while len(removidos) < gamma and indices:
            i, j = random.choice(indices)
            _, rota = sol[i]
            removidos.append( rota.pop(j) )
            indices = [(i, j) for i, (_, r) in enumerate(sol) for j in range(len(r))]
        return sol, removidos

    # --- remove os Î³ clientes com maior contribuiÃ§Ã£o de custo ---
    def _worst_cost_removal(self, solucao, gamma):
        """Remove clientes com maior contribuicao absoluta de custo na rota."""
        sol = self.copiar_solucao(solucao)
        impactos = []
        for i, (dpt, rota) in enumerate(sol):
            for j, cid in enumerate(rota):
                imp = self.calculador_de_costos.calcular_contribuicao((dpt, rota), cid, j)
                impactos.append((imp, i, j, cid))
        impactos.sort(key=lambda x: x[0], reverse=True)
        top = impactos[:min(gamma, len(impactos))]

        removidos = []
        by_route = {}
        for _, i, j, cid in top:
            by_route.setdefault(i, []).append((j, cid))

        for i, lst in by_route.items():
            for j, cid in sorted(lst, key=lambda x: x[0], reverse=True):
                sol[i][1].pop(j)
                removidos.append(cid)

        return sol, removidos


    # --- remove os Î³ clientes com maior (custo / demanda) ---
    def _worst_cost_per_demand_removal(self, solucao, gamma):
        """Remove clientes com maior razao entre contribuicao de custo e demanda."""
        sol = self.copiar_solucao(solucao)
        impactos = []
        for i, (dpt, rota) in enumerate(sol):
            for j, cid in enumerate(rota):
                custo = self.calculador_de_costos.calcular_contribuicao((dpt, rota), cid, j)
                demanda = self.problema_vrp.demandas[self.problema_vrp.id_para_indice_clientes[cid]]
                ratio = custo / (demanda + 1e-6)
                impactos.append((ratio, i, j, cid))
        impactos.sort(key=lambda x: x[0], reverse=True)
        top = impactos[:min(gamma, len(impactos))]

        removidos = []
        by_route = {}
        for _, i, j, cid in top:
            by_route.setdefault(i, []).append((j, cid))

        for i, lst in by_route.items():
            for j, cid in sorted(lst, key=lambda x: x[0], reverse=True):
                sol[i][1].pop(j)
                removidos.append(cid)

        return sol, removidos


    # --- remove Î³ rotas inteiras aleatÃ³rias ---
    def _random_route_removal(self, solucao, gamma):
        """Remove rotas inteiras escolhidas aleatoriamente."""
        sol = self.copiar_solucao(solucao)
        if not sol:
            return sol, []
        k = min(gamma, len(sol))
        escolhidas = random.sample(range(len(sol)), k)
        removidos = []
        for idx in sorted(escolhidas, reverse=True):
            _, rota = sol.pop(idx)
            removidos.extend(rota)
        return sol, removidos


    # --- remove as Î³ rotas de maior custo total ---
    def _worst_route_removal(self, solucao, gamma):
        """Remove as rotas de maior distancia total."""
        sol = self.copiar_solucao(solucao)
        custos = [
            (self.calculador_de_costos._calcular_distancia_rota(rota), i)
            for i, rota in enumerate(sol)
        ]
        custos.sort(key=lambda x: x[0], reverse=True)
        top = custos[:min(gamma, len(custos))]

        removidos = []
        for _, idx in sorted(top, key=lambda x: x[1], reverse=True):
            _, rota = sol.pop(idx)
            removidos.extend(rota)
        return sol, removidos


    # --- remoÃ§Ã£o gulosa sequencial: a cada passo tira o cliente de maior impacto recalculado ---
    def _greedy_sequential_removal(self, solucao, gamma):
        """Remove iterativamente o cliente com maior ganho local de remocao."""
        sol = self.copiar_solucao(solucao)
        removidos = []
        for _ in range(min(gamma, sum(len(r) for _, r in sol))):
            melhor = None
            melhor_imp = -float('inf')
            for i, (dpt, rota) in enumerate(sol):
                for j, cid in enumerate(rota):
                    imp = self.calculador_de_costos.calcular_contribuicao((dpt, rota), cid, j)
                    if imp > melhor_imp:
                        melhor_imp = imp
                        melhor = (i, j, cid)
            if not melhor:
                break
            i, j, cid = melhor
            sol[i][1].pop(j)
            removidos.append(cid)
        return sol, removidos

    # 1) Shaw Removal
    def _shaw_removal(self, solucao, gamma):
        """Remove clientes relacionados espacialmente e por demanda ao cliente base."""
        sol = self.copiar_solucao(solucao)
        # escolhe um cliente aleatÃ³rio
        all_clients = [cid for _, rota in sol for cid in rota]
        base = random.choice(all_clients)
        # calcula similaridade (por demanda, janelas e distÃ¢ncia euclidiana)
        sim = []
        idx_base = self.problema_vrp.id_para_indice_clientes[base]
        pos_base = self.problema_vrp.posicoes_clientes[idx_base]
        j0, j1 = self.problema_vrp.janelas_tempo[idx_base]
        d0 = self.problema_vrp.demandas[idx_base]
        for cid in all_clients:
            i = self.problema_vrp.id_para_indice_clientes[cid]
            pj = self.problema_vrp.posicoes_clientes[i]
            jw = self.problema_vrp.janelas_tempo[i]
            di = self.problema_vrp.demandas[i]
            distancia = np.linalg.norm(pos_base - pj)
            janela_diff = abs((jw[1]-jw[0]) - (j1-j0))
            demanda_diff = abs(di - d0)
            score = distancia + janela_diff + demanda_diff
            sim.append((score, cid))
        sim.sort(key=lambda x: x[0])
        removidos = [cid for _, cid in sim[:min(gamma, len(sim))]]
        # retira da sol
        for cid in removidos:
            for rota in sol:
                if cid in rota[1]:
                    rota[1].remove(cid)
                    break
        return sol, removidos

    # 2) Cluster Removal
    def _cluster_removal(self, solucao, gamma):
        """Agrupa clientes por KMeans e remove membros de clusters selecionados."""
        sol = self.copiar_solucao(solucao)
        coords = self.problema_vrp.posicoes_clientes
        k = max(1, len(coords)//gamma)
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(coords)
        labels = km.labels_
        # escolhe melhor cluster (maior somatÃ³rio de rota)
        cluster_cost = {}
        for cid in [c for _, rota in sol for c in rota]:
            i = self.problema_vrp.id_para_indice_clientes[cid]
            label = labels[i]
            # soma custo de inserir naquele cliente
            inc = self.calculador_de_costos.calcular_distancia(None, cid, 
                                                               depot=self.problema_vrp.selecionar_deposito_mais_proximo(cid))
            cluster_cost.setdefault(label, 0)
            cluster_cost[label] += inc
        worst_cluster = max(cluster_cost, key=cluster_cost.get)
        removidos = [cid for cid in [c for _, rota in sol for c in rota]
                     if labels[self.problema_vrp.id_para_indice_clientes[cid]] == worst_cluster][:gamma]
        for cid in removidos:
            for rota in sol:
                if cid in rota[1]:
                    rota[1].remove(cid)
                    break
        return sol, removidos

    # 3) Worst-Edge Removal
    def _worst_edge_removal(self, solucao, gamma):
        """Remove clientes incidentes as arestas mais longas da solucao."""
        sol = self.copiar_solucao(solucao)
        removidos = []
        while len(removidos) < gamma:
            # reconstroi edges a cada iteraÃ§Ã£o com o estado atual
            edges = []
            for depot, rota in sol:
                if not rota: continue
                seq = [depot] + rota + [depot]
                for u, v in zip(seq, seq[1:]):
                    if isinstance(u, int) and isinstance(v, str):
                        custo = self.calculador_de_costos.calcular_distancia(None, v, depot=u)
                    elif isinstance(u, str) and isinstance(v, int):
                        custo = self.calculador_de_costos.calcular_distancia(u, None, depot=v)
                    elif isinstance(u, str) and isinstance(v, str):
                        custo = self.calculador_de_costos.calcular_distancia(u, v)
                    else:
                        continue
                    edges.append((custo, u, v))
            if not edges: break
            edges.sort(key=lambda x: x[0], reverse=True)

            # remove o primeiro cliente elegÃ­vel da pior aresta
            removed_this_round = False
            for _, u, v in edges:
                for cand in (u, v):
                    if isinstance(cand, str) and cand not in removidos:
                        for rota in sol:
                            if cand in rota[1]:
                                rota[1].remove(cand)
                                removidos.append(cand)
                                removed_this_round = True
                                break
                    if removed_this_round: break
                if removed_this_round: break
            if not removed_this_round:
                break
        return sol, removidos



    # 4) Regret Removal
    def _regret_removal(self, solucao, gamma):
        """Remove clientes cuja reinsercao tende a ter maior arrependimento."""
        sol = self.copiar_solucao(solucao)
        regrets = []
        for depot, rota in sol:
            for cid in rota:
                custos = []
                for pos in range(len(rota) + 1):  # <<< NÃƒO use _candidate_positions_for aqui
                    if self.apoio_alns.verifica_insercao(cid, (depot, rota), pos):
                        inc = self.calculador_de_costos.calcular_contribuicao((depot, rota), cid, pos)
                        custos.append(inc)
                if len(custos) >= 2:
                    custos.sort()
                    regrets.append((custos[1] - custos[0], cid))
        regrets.sort(key=lambda x: x[0], reverse=True)
        removidos = [cid for _, cid in regrets[:gamma]]
        for cid in removidos:
            for rota in sol:
                if cid in rota[1]:
                    rota[1].remove(cid)
                    break
        return sol, removidos


    # 5) Time Window Removal
    def _time_window_removal(self, solucao, gamma):
        """Remove clientes com janelas de tempo mais apertadas."""
        sol = self.copiar_solucao(solucao)
        slacks = []
        for cid in [c for _, rota in sol for c in rota]:
            i = self.problema_vrp.id_para_indice_clientes[cid]
            start, end = self.problema_vrp.janelas_tempo[i]
            slacks.append((end - start, cid))
        slacks.sort(key=lambda x: x[0])  # menor folga primeiro
        removidos = [cid for _, cid in slacks[:gamma]]
        for cid in removidos:
            for rota in sol:
                if cid in rota[1]:
                    rota[1].remove(cid)
                    break
        return sol, removidos

    # 6) Route Length Removal
    def _route_length_removal(self, solucao, gamma):
        """Remove clientes de rotas longas, priorizando maiores ganhos internos."""
        sol = self.copiar_solucao(solucao)
        lengths = []
        for i, rota in enumerate(sol):
            cost = self.calculador_de_costos._calcular_distancia_rota(rota)
            lengths.append((cost, i))
        lengths.sort(key=lambda x: x[0], reverse=True)
        removidos = []
        for _, idx in lengths[:gamma]:
            removidos += sol[idx][1]
            sol[idx] = (sol[idx][0], [])
        return sol, removidos

    # 7) Geographic Removal
    def _geographic_removal(self, solucao, gamma):
        """Remove clientes proximos ao centro geografico da instancia."""
        sol = self.copiar_solucao(solucao)
        all_clients = [cid for _, rota in sol for cid in rota]
        centro = np.mean(self.problema_vrp.posicoes_clientes, axis=0)
        dists = []
        for cid in all_clients:
            i = self.problema_vrp.id_para_indice_clientes[cid]
            pos = self.problema_vrp.posicoes_clientes[i]
            dists.append((np.linalg.norm(pos-centro), cid))
        dists.sort(key=lambda x: x[0])
        removidos = [cid for _, cid in dists[:gamma]]
        for cid in removidos:
            for rota in sol:
                if cid in rota[1]:
                    rota[1].remove(cid)
                    break
        return sol, removidos

    # 8) Randomized Worst Removal
    def _randomized_worst_removal(
        self,
        solucao,
        gamma,
        K=DESTROY_RANDOMIZED_WORST_TOP_K,
    ):
        """Remove uma amostra aleatoria entre os piores ganhos de remocao."""
        sol = self.copiar_solucao(solucao)
        contribs = []
        for depot, rota in sol:
            for cid in rota:
                c = self.calculador_de_costos.calcular_contribuicao((depot, rota), cid, rota.index(cid))
                contribs.append((c, cid))
        contribs.sort(key=lambda x: x[0], reverse=True)
        topK = contribs[:min(K, len(contribs))]
        removidos = [cid for _, cid in random.sample(topK, min(gamma, len(topK)))]
        for cid in removidos:
            for rota in sol:
                if cid in rota[1]:
                    rota[1].remove(cid)
                    break
        return sol, removidos

    # 9) Adaptive Removal (exemplo simples)
    def _adaptive_removal(self, solucao, gamma):
        # escolhe aleatoriamente entre os outros operadores de destruiÃ§Ã£o
        """Escolhe dinamicamente uma estrategia destrutiva cadastrada."""
        ops = []
        for op in self._operadores.values():
            if op is self._adaptive_removal:
                continue
            if op not in ops:
                ops.append(op)
        escolha = random.choice(ops)
        return escolha(solucao, gamma)

    # 10) No-Op Destroy
    def _noop_destroy(self, solucao, gamma):
        """Não altera a solução e não remove clientes."""
        _ = gamma
        return self.copiar_solucao(solucao), []

    # 11) Related Removal
    def _related_removal(self, solucao, gamma):
        """Remove cliente base aleatório e seus vizinhos mais próximos por distância."""
        sol = self.copiar_solucao(solucao)
        disponiveis = self._all_customers(sol)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        base = random.choice(disponiveis)
        proximos = sorted(
            [cid for cid in disponiveis if cid != base],
            key=lambda cid: self.calculador_de_costos.calcular_distancia(base, cid),
        )[: max(0, q - 1)]
        removidos = self._remove_customer_ids(sol, [base] + proximos)
        return sol, removidos

    # 12) Related Demand Removal
    def _related_demand_removal(self, solucao, gamma):
        """Remove clientes com demanda mais parecida à do cliente base."""
        sol = self.copiar_solucao(solucao)
        disponiveis = self._all_customers(sol)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        base = random.choice(disponiveis)
        d0 = self.problema_vrp.demandas[self.problema_vrp.id_para_indice_clientes[base]]
        proximos = sorted(
            [cid for cid in disponiveis if cid != base],
            key=lambda cid: abs(
                self.problema_vrp.demandas[self.problema_vrp.id_para_indice_clientes[cid]] - d0
            ),
        )[: max(0, q - 1)]
        removidos = self._remove_customer_ids(sol, [base] + proximos)
        return sol, removidos

    # 13) Node Neighbourhood Removal
    def _node_neighbourhood_removal(self, solucao, gamma):
        """Remove vizinhos por distância retangular (Chebyshev) em torno de um cliente base."""
        sol = self.copiar_solucao(solucao)
        disponiveis = self._all_customers(sol)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        base = random.choice(disponiveis)
        i0 = self.problema_vrp.id_para_indice_clientes[base]
        x0, y0 = self.problema_vrp.posicoes_clientes[i0]
        proximos = sorted(
            [cid for cid in disponiveis if cid != base],
            key=lambda cid: max(
                abs(self.problema_vrp.posicoes_clientes[self.problema_vrp.id_para_indice_clientes[cid]][0] - x0),
                abs(self.problema_vrp.posicoes_clientes[self.problema_vrp.id_para_indice_clientes[cid]][1] - y0),
            ),
        )[: max(0, q - 1)]
        removidos = self._remove_customer_ids(sol, [base] + proximos)
        return sol, removidos

    # 14) Zone Removal
    def _zone_removal(self, solucao, gamma):
        """Remove vizinhos por distância Manhattan em torno de um cliente base."""
        sol = self.copiar_solucao(solucao)
        disponiveis = self._all_customers(sol)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        base = random.choice(disponiveis)
        i0 = self.problema_vrp.id_para_indice_clientes[base]
        x0, y0 = self.problema_vrp.posicoes_clientes[i0]
        proximos = sorted(
            [cid for cid in disponiveis if cid != base],
            key=lambda cid: abs(
                self.problema_vrp.posicoes_clientes[self.problema_vrp.id_para_indice_clientes[cid]][0] - x0
            )
            + abs(
                self.problema_vrp.posicoes_clientes[self.problema_vrp.id_para_indice_clientes[cid]][1] - y0
            ),
        )[: max(0, q - 1)]
        removidos = self._remove_customer_ids(sol, [base] + proximos)
        return sol, removidos

    # 15) Pair Removal
    def _pair_removal(self, solucao, gamma):
        """Remove pares (cliente + vizinho mais próximo)."""
        sol = self.copiar_solucao(solucao)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        pool = set(self._all_customers(sol))
        escolhidos = []
        while len(escolhidos) + 1 < q and pool:
            base = random.choice(list(pool))
            pool.remove(base)
            escolhidos.append(base)
            if not pool:
                break
            par = min(pool, key=lambda cid: self.calculador_de_costos.calcular_distancia(base, cid))
            pool.remove(par)
            escolhidos.append(par)

        if len(escolhidos) < q and pool:
            escolhidos.append(random.choice(list(pool)))

        removidos = self._remove_customer_ids(sol, escolhidos)
        return sol, removidos

    # 16) Route Neighbourhood Removal
    def _route_neighbourhood_removal(self, solucao, gamma):
        """Remove pares de clientes mais próximos entre duas rotas aleatórias."""
        sol = self.copiar_solucao(solucao)
        q = self._effective_q(sol, gamma)
        removidos = []

        while len(removidos) < q:
            idx_rotas = [i for i, (_, rota) in enumerate(sol) if rota]
            if not idx_rotas:
                break

            if len(idx_rotas) >= 2:
                i, j = random.sample(idx_rotas, 2)
                rota_i = sol[i][1]
                rota_j = sol[j][1]
                pares = [
                    (self.calculador_de_costos.calcular_distancia(c1, c2), c1, c2)
                    for c1 in rota_i
                    for c2 in rota_j
                ]
                _, c1, c2 = min(pares, key=lambda x: x[0])
                trial = [c1, c2]
            else:
                trial = random.sample(self._all_customers(sol), min(2, q - len(removidos)))

            for cid in trial:
                if len(removidos) >= q or cid in removidos:
                    continue
                if self._remove_customer_ids(sol, [cid]):
                    removidos.append(cid)

            if not trial:
                break

        return sol, removidos

    # 17) Historical Pair Removal
    def _historical_pair_removal(self, solucao, gamma):
        """Remove clientes historicamente mais co-ocorrentes com cliente base."""
        sol = self.copiar_solucao(solucao)
        disponiveis = self._all_customers(sol)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        for _, rota in sol:
            uniq = list(dict.fromkeys(rota))
            for a, b in itertools.permutations(uniq, 2):
                k = (a, b)
                self._same_route_frequency[k] = self._same_route_frequency.get(k, 0) + 1

        base = random.choice(disponiveis)
        proximos = sorted(
            [cid for cid in disponiveis if cid != base],
            key=lambda cid: self._same_route_frequency.get((base, cid), 0),
            reverse=True,
        )[: max(0, q - 1)]
        removidos = self._remove_customer_ids(sol, [base] + proximos)
        return sol, removidos

    # 18) Facility Swap Removal
    def _facility_swap_removal(self, solucao, gamma):
        """Troca depósito de rotas quando há múltiplos depósitos; não remove clientes."""
        _ = gamma
        sol = self.copiar_solucao(solucao)
        if self.problema_vrp.num_depositos < 2:
            return sol, []

        usados = {d for d, rota in sol if rota}
        if not usados:
            return sol, []
        fechados = [d for d in range(self.problema_vrp.num_depositos) if d not in usados]

        if fechados:
            d_close = random.choice(list(usados))
            d_open = min(fechados, key=lambda d: self.problema_vrp.distancias[d_close, d])
            for k, (d, rota) in enumerate(sol):
                if d != d_close or not rota:
                    continue
                cand = (d_open, rota)
                if self.problema_vrp.verificar_viabilidade_rota(cand):
                    sol[k] = cand
            return sol, []

        if len(usados) >= 2:
            d1, d2 = random.sample(list(usados), 2)
            for k, (d, rota) in enumerate(sol):
                if d == d1 and rota:
                    cand = (d2, rota)
                    if self.problema_vrp.verificar_viabilidade_rota(cand):
                        sol[k] = cand
                        break

        return sol, []

    # 19) Related Duration Removal
    def _related_duration_removal(self, solucao, gamma):
        """Remove clientes com tempo de serviço mais parecido ao do cliente base."""
        sol = self.copiar_solucao(solucao)
        disponiveis = self._all_customers(sol)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        base = random.choice(disponiveis)
        t0 = self.problema_vrp.tempos_servico[self.problema_vrp.id_para_indice_clientes[base]]
        proximos = sorted(
            [cid for cid in disponiveis if cid != base],
            key=lambda cid: abs(
                self.problema_vrp.tempos_servico[self.problema_vrp.id_para_indice_clientes[cid]] - t0
            ),
        )[: max(0, q - 1)]
        removidos = self._remove_customer_ids(sol, [base] + proximos)
        return sol, removidos

    # 20) Greedy Route Min Removal
    def _greedy_route_min_removal(self, solucao, gamma):
        """Remove clientes das rotas mais curtas primeiro."""
        sol = self.copiar_solucao(solucao)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        ranked = [
            i
            for _, i in sorted(
                [
                    (self.calculador_de_costos._calcular_distancia_rota((d, rota)), idx)
                    for idx, (d, rota) in enumerate(sol)
                    if rota
                ],
                key=lambda x: x[0],
            )
        ]
        removidos = self._remove_from_ranked_routes(sol, ranked, q)
        return sol, removidos

    # 21) Capacity Deviate Removal
    def _capacity_deviate_removal(self, solucao, gamma):
        """Remove clientes das rotas com maior desvio de carga para a média."""
        sol = self.copiar_solucao(solucao)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        cargas = [self._route_load(rota) for _, rota in sol if rota]
        if not cargas:
            return sol, []
        media = sum(cargas) / len(cargas)
        ranked = [
            i
            for _, i in sorted(
                [
                    (abs(self._route_load(rota) - media), idx)
                    for idx, (_, rota) in enumerate(sol)
                    if rota
                ],
                key=lambda x: x[0],
                reverse=True,
            )
        ]
        removidos = self._remove_from_ranked_routes(sol, ranked, q)
        return sol, removidos

    # 22) Greedy Capacity Max Removal
    def _greedy_capacity_max_removal(self, solucao, gamma):
        """Remove clientes das rotas mais carregadas primeiro."""
        sol = self.copiar_solucao(solucao)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        ranked = [
            i
            for _, i in sorted(
                [(self._route_load(rota), idx) for idx, (_, rota) in enumerate(sol) if rota],
                key=lambda x: x[0],
                reverse=True,
            )
        ]
        removidos = self._remove_from_ranked_routes(sol, ranked, q)
        return sol, removidos

    # 23) Greedy Capacity Min Removal
    def _greedy_capacity_min_removal(self, solucao, gamma):
        """Remove clientes das rotas menos carregadas primeiro."""
        sol = self.copiar_solucao(solucao)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        ranked = [
            i
            for _, i in sorted(
                [(self._route_load(rota), idx) for idx, (_, rota) in enumerate(sol) if rota],
                key=lambda x: x[0],
            )
        ]
        removidos = self._remove_from_ranked_routes(sol, ranked, q)
        return sol, removidos

    # 24) Historical Knowledge Removal
    def _historical_knowledge_removal(self, solucao, gamma):
        """Remove clientes com maior desvio de ganho frente ao melhor histórico."""
        sol = self.copiar_solucao(solucao)
        q = self._effective_q(sol, gamma)
        disponiveis = self._all_customers(sol)
        if q <= 0 or not disponiveis:
            return sol, []

        ganhos = self._compute_removal_gains(sol)
        for cid in disponiveis:
            self._smallest_removal_gain[cid] = min(
                self._smallest_removal_gain.get(cid, float("inf")),
                ganhos.get(cid, 0.0),
            )

        if self._historical_first_iteration:
            escolhidos = sorted(disponiveis, key=lambda cid: ganhos.get(cid, 0.0), reverse=True)[:q]
            self._historical_first_iteration = False
        else:
            desv = {
                cid: ganhos.get(cid, 0.0) - self._smallest_removal_gain.get(cid, ganhos.get(cid, 0.0))
                for cid in disponiveis
            }
            escolhidos = sorted(disponiveis, key=lambda cid: desv[cid], reverse=True)[:q]

        removidos = self._remove_customer_ids(sol, escolhidos)
        return sol, removidos

    # 25) Same Facility Removal
    def _same_facility_removal(self, solucao, gamma):
        """Remove clientes (maior ganho) do depósito com menor número de clientes alocados."""
        sol = self.copiar_solucao(solucao)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        count_por_depot = {}
        for d, rota in sol:
            if rota:
                count_por_depot[d] = count_por_depot.get(d, 0) + len(rota)
        if not count_por_depot:
            return sol, []

        depot_alvo = min(count_por_depot, key=count_por_depot.get)
        scored = []
        for d, rota in sol:
            if d != depot_alvo:
                continue
            for pos, cid in enumerate(rota):
                scored.append((self._removal_gain(d, rota, pos), cid))
        escolhidos = [cid for _, cid in sorted(scored, key=lambda x: x[0], reverse=True)[:q]]
        removidos = self._remove_customer_ids(sol, escolhidos)

        if len(removidos) < q:
            rest = [cid for cid in self._all_customers(sol) if cid not in removidos]
            extra = min(q - len(removidos), len(rest))
            if extra > 0:
                removidos.extend(self._remove_customer_ids(sol, random.sample(rest, extra)))

        return sol, removidos

    # 26) Forbidden Random Removal
    def _forbidden_random_removal(self, solucao, gamma):
        """Prioriza clientes que ficaram várias iterações sem serem removidos."""
        sol = self.copiar_solucao(solucao)
        disponiveis = self._all_customers(sol)
        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        all_ids = list(self.problema_vrp.id_para_indice_clientes.keys())
        for cid in all_ids:
            self._non_removal_count.setdefault(cid, 0)

        elegiveis = [
            cid for cid in disponiveis
            if self._non_removal_count.get(cid, 0) >= DESTROY_FORBIDDEN_RANDOM_MIN_ITERS
        ]

        if len(elegiveis) >= q:
            escolhidos = random.sample(elegiveis, q)
        else:
            restantes = [cid for cid in disponiveis if cid not in elegiveis]
            faltam = min(q - len(elegiveis), len(restantes))
            escolhidos = elegiveis + (random.sample(restantes, faltam) if faltam > 0 else [])

        removidos = self._remove_customer_ids(sol, escolhidos)
        removidos_set = set(removidos)

        for cid in all_ids:
            if cid in removidos_set:
                self._non_removal_count[cid] = 0
            elif cid in disponiveis:
                self._non_removal_count[cid] = self._non_removal_count.get(cid, 0) + 1

        return sol, removidos

    # 27) Facility Close Removal
    def _facility_close_removal(self, solucao, gamma):
        """Fecha um depósito ativo removendo clientes ligados a ele."""
        sol = self.copiar_solucao(solucao)
        if self.problema_vrp.num_depositos < 2:
            return sol, []

        ativos = {d for d, rota in sol if rota}
        if len(ativos) <= 1:
            return sol, []

        depot_close = random.choice(list(ativos))
        clientes_depot = [cid for d, rota in sol if d == depot_close for cid in rota]
        if not clientes_depot:
            return sol, []

        if DESTROY_FACILITY_CLOSE_REMOVE_ALL:
            escolhidos = clientes_depot
        else:
            q = min(max(1, int(gamma)), len(clientes_depot))
            escolhidos = random.sample(clientes_depot, q)

        removidos = self._remove_customer_ids(sol, escolhidos)
        return sol, removidos

    # 28) Facility Open Removal
    def _facility_open_removal(self, solucao, gamma):
        """Seleciona depósito fechado e remove clientes mais próximos dele."""
        sol = self.copiar_solucao(solucao)
        if self.problema_vrp.num_depositos < 2:
            return sol, []

        q = self._effective_q(sol, gamma)
        if q <= 0:
            return sol, []

        ativos = {d for d, rota in sol if rota}
        fechados = [d for d in range(self.problema_vrp.num_depositos) if d not in ativos]
        if not fechados:
            return sol, []

        depot_open = random.choice(fechados)
        disponiveis = self._all_customers(sol)
        ranked = sorted(
            disponiveis,
            key=lambda cid: self.calculador_de_costos.calcular_distancia(None, cid, depot=depot_open),
        )
        removidos = self._remove_customer_ids(sol, ranked[:q])
        return sol, removidos



__all__ = ["HeuristicasDestrutivas"]
