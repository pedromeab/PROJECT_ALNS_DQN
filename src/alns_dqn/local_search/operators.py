"""Wrappers para operadores de busca local.

Disponibiliza chamadas auxiliares para `two_opt`, `three_opt_incremental` e busca local
executadas pela classe `ALNS`."""

from __future__ import annotations

from typing import List, Tuple

from ..alns.engine import ALNS
from ..config import (
    LOCAL_SEARCH_MAX_GLOBAL_ITERS,
    LOCAL_SEARCH_MAX_ITER_TWO_OPT,
    LOCAL_SEARCH_THREE_OPT_MAX_ITER,
    LOCAL_SEARCH_TWO_OPT_MAX_ITER,
    LOCAL_SEARCH_USE_3OPT,
)


def two_opt(alns: ALNS, rota: Tuple[int, List[str]], max_iter: int = LOCAL_SEARCH_TWO_OPT_MAX_ITER):
    """Executa o operador 2-opt implementado pela instancia de ALNS."""
    return alns.two_opt(rota, max_iter=max_iter)


def three_opt_incremental(
    alns: ALNS,
    rota: Tuple[int, List[str]],
    max_iter: int = LOCAL_SEARCH_THREE_OPT_MAX_ITER,
):
    """Executa o operador 3-opt incremental implementado pela instancia de ALNS."""
    return alns.three_opt_incremental(rota, max_iter=max_iter)


def busca_local(
    alns: ALNS,
    solucao,
    max_global_iters: int = LOCAL_SEARCH_MAX_GLOBAL_ITERS,
    max_iter_two_opt: int = LOCAL_SEARCH_MAX_ITER_TWO_OPT,
    use_3opt: bool = LOCAL_SEARCH_USE_3OPT,
):
    """Aplica a busca local completa configurada na instancia de ALNS."""
    return alns.busca_local(
        solucao,
        max_global_iters=max_global_iters,
        max_iter_two_opt=max_iter_two_opt,
        use_3opt=use_3opt,
    )


__all__ = ["two_opt", "three_opt_incremental", "busca_local"]
