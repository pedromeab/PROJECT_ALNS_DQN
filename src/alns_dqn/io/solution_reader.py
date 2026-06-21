"""Leitura e avaliacao de solucoes de referencia em formato `.sol`.

Os arquivos CVRPLIB/Golden usados no projeto geralmente possuem linhas
``Route #k: ...`` com ids numericos de clientes e uma linha final ``Cost ...``.
Este modulo converte essas rotas para o formato interno ``(depot, [cliente_id])``.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, List, Tuple

from ..core.costs import CalculadorDeCustos
from ..core.vrp_instance import VRP_instance

Solution = List[Tuple[int, List[str]]]


def _resolve_customer_id(
    token: str,
    vrp: VRP_instance,
    prefer_numeric_offset: bool = False,
) -> str:
    """Converte um token de rota do `.sol` para um id de cliente da instancia."""
    raw = str(token).strip()
    candidates = [raw]
    if raw.upper().startswith("C"):
        candidates.append(raw.upper())
    else:
        try:
            as_int = int(float(raw))
            if prefer_numeric_offset:
                candidates.extend([f"C{as_int + 1}", f"cliente_{as_int + 1}"])
            candidates.extend([f"C{as_int}", f"cliente_{as_int}", f"cliente_{as_int - 1}"])
            if not prefer_numeric_offset:
                candidates.extend([f"C{as_int + 1}", f"cliente_{as_int + 1}"])
        except ValueError:
            pass

    for cid in candidates:
        if cid in vrp.id_para_indice_clientes:
            return cid
    raise ValueError(f"Cliente do arquivo .sol nao encontrado na instancia: {token}")


def ler_solucao_sol(path: str | Path, vrp: VRP_instance, depot: int = 0) -> tuple[Solution, float | None]:
    """Le um arquivo `.sol` e devolve rotas internas mais custo declarado.

    Args:
        path: Caminho do arquivo `.sol`.
        vrp: Instancia usada para mapear tokens numericos para ids internos.
        depot: Deposito associado as rotas do arquivo. Instancias CVRPLIB usadas
            aqui possuem um unico deposito, portanto o padrao e ``0``.
    """
    sol_path = Path(path)
    if not sol_path.exists():
        raise FileNotFoundError(f"Arquivo de solucao nao encontrado: {sol_path}")

    routes: Solution = []
    reported_cost: float | None = None
    prefer_numeric_offset = (
        "C1" not in vrp.id_para_indice_clientes
        and "C2" in vrp.id_para_indice_clientes
    )
    route_re = re.compile(r"^\s*Route\s*#?\s*\d+\s*:\s*(.*)$", re.IGNORECASE)
    cost_re = re.compile(r"^\s*(?:Cost|Objective|Value)\s*:?\s+([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)

    for line in sol_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        route_match = route_re.match(line)
        if route_match:
            tokens = route_match.group(1).split()
            clientes = [_resolve_customer_id(tok, vrp, prefer_numeric_offset) for tok in tokens]
            if clientes:
                routes.append((int(depot), clientes))
            continue

        cost_match = cost_re.match(line)
        if cost_match:
            reported_cost = float(cost_match.group(1))

    if not routes:
        raise ValueError(f"Nenhuma rota encontrada em: {sol_path}")
    return routes, reported_cost


def avaliar_solucao_referencia(
    solucao: Solution,
    vrp: VRP_instance,
    calculador: CalculadorDeCustos,
) -> dict[str, Any]:
    """Calcula metricas basicas de cobertura, viabilidade e custo da solucao."""
    clientes = [cid for _, rota in solucao for cid in rota]
    contagem = Counter(clientes)
    todos = set(vrp.id_para_indice_clientes.keys())
    presentes = set(clientes)
    rotas_viaveis = [vrp.verificar_viabilidade_rota(rota) for rota in solucao]
    return {
        "num_routes": int(len(solucao)),
        "num_customers": int(len(clientes)),
        "missing_customers": sorted(todos - presentes),
        "duplicate_customers": sorted(cid for cid, qtd in contagem.items() if qtd > 1),
        "all_routes_feasible": bool(all(rotas_viaveis)),
        "cost": float(calculador.calcular_custo_total(solucao)),
    }


__all__ = ["ler_solucao_sol", "avaliar_solucao_referencia"]
