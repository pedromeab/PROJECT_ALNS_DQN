"""Construtores de solução inicial e rotinas de reparo.

Contém heurísticas para gerar solução inicial tipo sweep e para reparar soluções
inviáveis antes das iterações ALNS."""

from __future__ import annotations

import math
from typing import List, Tuple

from ..core.vrp_instance import VRP_instance
def reparar_solucao_inicial(vrp: VRP_instance,
                            construtor: 'HeuristicasConstrutivas',
                            sol: List[Tuple[int, List[str]]]
) -> List[Tuple[int, List[str]]]:
    """Repara a solucao inicial removendo violações e reinserindo clientes.

    Cada rota e reconstruida incrementalmente. Clientes que quebram capacidade,
    janela de tempo ou limite de rota sao colocados em uma fila de faltantes e
    reinseridos pelo construtor informado.
    """
    presentes = {c for _, r in sol for c in r}
    todos = set(vrp.id_para_indice_clientes.keys())
    faltantes = list(todos - presentes)

    # alÃ©m disso, varre cada rota e tira clientes atÃ© ficar viÃ¡vel
    nova = []
    for depot, rota in sol:
        work = []
        for cid in rota:
            # tenta anexar mantendo viÃ¡vel; caso contrÃ¡rio, empilha pra inserir depois
            if vrp.verificar_viabilidade_rota((depot, work + [cid])):
                work.append(cid)
            else:
                faltantes.append(cid)
        if work:
            nova.append((depot, work))

    if faltantes:
        nova = construtor._greedy_insertion(nova, faltantes)  # jÃ¡ respeita TW
    return nova


# ============================
# Classe VRP_instance
# ============================

def gerar_solucao_sweep(vrp: VRP_instance) -> List[Tuple[int, List[str]]]:
    """Gera uma solucao inicial pelo criterio angular sweep.

    Os clientes sao ordenados pelo angulo em relacao ao primeiro deposito e
    agrupados enquanto a capacidade permite. A viabilidade temporal completa e
    tratada posteriormente por ``reparar_solucao_inicial``.
    """
    deposito = vrp.posicoes_depositos[0]  # Assumindo 1 depÃ³sito
    depot_x, depot_y = deposito
    angulos_clientes = []

    for i, (x, y) in enumerate(vrp.posicoes_clientes):
        dx, dy = x - depot_x, y - depot_y
        angulo = math.atan2(dy, dx)
        angulo = angulo if angulo >= 0 else (2 * math.pi + angulo)
        angulos_clientes.append((angulo, i))

    # Ordena os clientes por Ã¢ngulo crescente
    angulos_clientes.sort()

    solucao = []
    rota_atual = []
    carga_atual = 0
    depot_index = 0  # Ãºnico depÃ³sito

    for _, idx_cliente in angulos_clientes:
        demanda = vrp.demandas[idx_cliente]
        if carga_atual + demanda <= vrp.capacidade_veiculo:
            rota_atual.append(vrp.ids_clientes[idx_cliente])
            carga_atual += demanda
        else:
            solucao.append((depot_index, rota_atual))
            rota_atual = [vrp.ids_clientes[idx_cliente]]
            carga_atual = demanda

    if rota_atual:
        solucao.append((depot_index, rota_atual))

    return solucao


# ---------------------------
# Classe ALNS Integrada com DQN
# ---------------------------

__all__ = ["reparar_solucao_inicial", "gerar_solucao_sweep"]
