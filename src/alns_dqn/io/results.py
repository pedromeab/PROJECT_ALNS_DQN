"""Persistência de resultados e relatórios de execução.

Salva custo objetivo, rotas finais e estatísticas de uso/peso das heurísticas."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from ..core.costs import CalculadorDeCustos
def salvar_resultados(nome_arquivo: str,
                    custo_objetivo: float,
                    rotas: List[Tuple[int, List[str]]],
                    tempo_execucao: float,
                    pairs: List[Tuple[Any, Any]],
                    uso_pairs: Dict[Tuple[str, str], int],
                    pair_weights: List[float],
                    calculador: CalculadorDeCustos) -> None:
    """Escreve o relatorio textual de uma execucao ALNS.

    O arquivo inclui valor objetivo, tempo total, rotas com demanda e duracao,
    alem do uso e peso final de cada par destrutivo/construtivo. Rotas inviaveis
    sao marcadas no campo de tempo quando o calculador retorna infinito.
    """
    tempos_por_rota = calculador.calcular_tempos_por_rota_coerente(rotas)
    demandas_por_rota = calculador.calcular_demanda_total_por_rota(rotas)
    
    with open(nome_arquivo, "w") as f:
        f.write("Resultado Final do ALNS\n")
        f.write("========================\n")
        f.write(f"Valor da FunÃ§Ã£o Objetivo: {custo_objetivo:.2f}\n")
        f.write(f"Tempo Total de ExecuÃ§Ã£o: {tempo_execucao:.4f} s\n\n")
        f.write("Rotas Encontradas:\n")
        for i, ((depot, clientes), tempo, demanda) in enumerate(zip(rotas, tempos_por_rota, demandas_por_rota), start=1):
            f.write(f"  Rota {i}:\n")
            f.write(f"    - DepÃ³sito: {depot}\n")
            f.write(f"    - Clientes: {clientes}\n")
            tempo_txt = "inviÃ¡vel" if not np.isfinite(tempo) else f"{tempo:.2f}"
            f.write(f"    - Tempo total da rota: {tempo_txt}\n")

            f.write(f"    - Demanda total coletada: {demanda}\n\n")
        f.write("Pares de HeurÃ­sticas (Destrutiva, Construtiva) e seus Pesos:\n")
        for idx, (destr, constr) in enumerate(pairs):
            nome_destr = destr.nome
            nome_constr = constr.nome
            uso = uso_pairs.get((nome_destr, nome_constr), 0)
            peso = pair_weights[idx]
            f.write(f"  ({nome_destr}, {nome_constr}): usado {uso} vezes, peso final = {peso:.2f}\n")
        f.write("\nFim do RelatÃ³rio\n")


__all__ = ["salvar_resultados"]
