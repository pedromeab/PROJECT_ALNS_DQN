"""Fábrica de instâncias VRP (arquivo ou geração sintética).

Encapsula construção do objeto de problema e pré-processamentos necessários para execução."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from ..config import (
    DEFAULT_CAPACIDADE_VEICULO,
    DEFAULT_NUM_CLIENTES,
    DEFAULT_NUM_DEPOSITOS,
    DEFAULT_PRECOMPUTE_KNN,
    DEFAULT_TEMPO_MAXIMO_ROTA,
    SEED,
)
from ..core.vrp_instance import VRP_instance
from .instance_reader import ler_instancia_arquivo
def gerar_dados_vrp(num_clientes: int, num_depositos: int, seed: int = SEED) -> Dict[str, Any]:
    """Gera uma instancia sintetica pequena para execucoes sem arquivo externo.

    A rotina cria coordenadas aleatorias, demandas e tempos de servico simples.
    Ela e util para smoke tests e exemplos, enquanto experimentos reprodutiveis
    devem preferir instancias Solomon/VRPLIB carregadas de arquivo.
    """
    np.random.seed(seed)
    ids_clientes = [f'cliente_{i+1}' for i in range(num_clientes)]
    ids_depositos = [f'deposito_{i+1}' for i in range(num_depositos)]
    posicoes_clientes = np.random.rand(num_clientes, 2) * 100
    posicoes_depositos = np.random.rand(num_depositos, 2) * 100
    demandas = np.random.randint(10, 30, size=num_clientes).tolist()
    tempos_servico = np.random.randint(5, 15, size=num_clientes).tolist()
    janelas_tempo = [(0, 100) for _ in range(num_clientes)]
    return {
        'ids_clientes': ids_clientes,
        'ids_depositos': ids_depositos,
        'posicoes_clientes': posicoes_clientes,
        'posicoes_depositos': posicoes_depositos,
        'demandas': demandas,
        'tempos_servico': tempos_servico,
        'janelas_tempo': janelas_tempo
    }


def main_instance(
    num_clientes: int = DEFAULT_NUM_CLIENTES,
    num_depositos: int = DEFAULT_NUM_DEPOSITOS,
    capacidade_veiculo: int = DEFAULT_CAPACIDADE_VEICULO,
    tempo_maximo_rota: float = DEFAULT_TEMPO_MAXIMO_ROTA,
    arquivo_instancia: Optional[str] = None,
) -> VRP_instance:
    """Constroi e pre-processa a instancia VRP usada pelo ALNS.

    Quando ``arquivo_instancia`` e informado, o arquivo e normalizado por
    ``ler_instancia_arquivo``. Caso contrario, uma instancia sintetica e gerada.
    Em ambos os casos, a estrutura final recebe KNN precomputado para acelerar
    heuristicas de remocao e reparo.
    """
    if arquivo_instancia is not None:
        dados = ler_instancia_arquivo(arquivo_instancia)
        num_clientes = len(dados["ids_clientes"])
        num_depositos = len(dados["ids_depositos"])
        capacidade_veiculo = int(dados.get("capacidade_veiculo", capacidade_veiculo))
        tempo_maximo_rota = float(dados.get("tempo_maximo_rota", tempo_maximo_rota))
    else:
        dados = gerar_dados_vrp(num_clientes, num_depositos, SEED)
    problema_vrp = VRP_instance(
        num_clientes=num_clientes,
        num_depositos=num_depositos,
        capacidade_veiculo=capacidade_veiculo,
        posicoes_clientes=dados['posicoes_clientes'],
        demandas=dados['demandas'],
        janelas_tempo=dados['janelas_tempo'],
        tempos_servico=dados['tempos_servico'],
        posicoes_depositos=dados['posicoes_depositos'],
        seed=SEED,
        ids_clientes=dados['ids_clientes'],
        ids_depositos=dados['ids_depositos'],
        tempo_maximo_rota=tempo_maximo_rota,
        distancias_override=dados.get("distancias_override"),
    )
    problema_vrp.precompute_knn(k=DEFAULT_PRECOMPUTE_KNN)
    problema_vrp.plotar_rotas()
    return problema_vrp


__all__ = ["gerar_dados_vrp", "main_instance"]
