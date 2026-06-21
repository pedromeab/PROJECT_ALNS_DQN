"""Cálculo de custos e métricas derivadas de rotas.

Fornece funções de distância/custo total, deltas para operadores locais e medidas de
tempo e demanda por rota."""

from __future__ import annotations

from typing import List, Optional, Tuple

from .vrp_instance import VRP_instance
class CalculadorDeCustos:
    """Calculador de distancia, demanda e duracao para solucoes VRP.

    Encapsula a matriz de distancias da instancia e fornece operacoes usadas por
    heuristicas destrutivas, construtivas, busca local e relatorios finais.
    """

    def __init__(self, problema_vrp: VRP_instance) -> None:
        """Prepara caches de indices e matriz para calculos frequentes de custo."""
        self.problema_vrp = problema_vrp
        self._num_depositos = int(self.problema_vrp.num_depositos)
        self._idx_cliente_global = {
            cid: self._num_depositos + int(local_idx)
            for cid, local_idx in self.problema_vrp.id_para_indice_clientes.items()
        }
        self._dist = self.problema_vrp.distancias

    def calcular_distancia(self, id_origem: Optional[str], id_destino: Optional[str], depot: Optional[int] = None) -> float:
        """Retorna a distancia entre dois clientes ou entre cliente e deposito.

        Use ``None`` em origem ou destino para representar o deposito da rota.
        Quando ``depot`` nao e informado, o deposito mais proximo do cliente e
        usado como fallback.
        """
        if id_origem is None:
            if id_destino is not None:
                indice_origem = depot if depot is not None else self.problema_vrp.selecionar_deposito_mais_proximo(id_destino)
            else:
                indice_origem = depot if depot is not None else 0
        else:
            indice_origem = self._idx_cliente_global.get(str(id_origem))
            if indice_origem is None:
                raise ValueError(f"Cliente {id_origem} não encontrado!")
        if id_destino is None:
            if id_origem is not None:
                indice_destino = depot if depot is not None else self.problema_vrp.selecionar_deposito_mais_proximo(id_origem)
            else:
                indice_destino = depot if depot is not None else 0
        else:
            indice_destino = self._idx_cliente_global.get(str(id_destino))
            if indice_destino is None:
                raise ValueError(f"Cliente {id_destino} não encontrado!")
        return float(self._dist[indice_origem][indice_destino])

    def _calcular_distancia_rota(self, rota: Tuple[int, List[str]]) -> float:
        """Calcula a distancia total deposito-clientes-deposito de uma rota."""
        depot, clientes = rota
        if not clientes:
            return 0.0
        idx_global = self._idx_cliente_global
        dist = self._dist
        prev = int(depot)
        total = 0.0
        for cid in clientes:
            curr = idx_global.get(str(cid))
            if curr is None:
                raise ValueError(f"Cliente {cid} não encontrado!")
            total += float(dist[prev, curr])
            prev = curr
        total += float(dist[prev, int(depot)])
        return total

    def calcular_custo_total(self, solucao: List[Tuple[int, List[str]]]) -> float:
        """Soma as distancias de todas as rotas da solucao."""
        return sum(self._calcular_distancia_rota(rota) for rota in solucao)

    def calcular_contribuicao(self, rota: Tuple[int, List[str]], cliente_id: str, posicao: int) -> float:
        """Calcula o delta de inserir ou remover um cliente em uma posicao.

        Quando ``cliente_id`` ja ocupa ``posicao`` na rota, o valor retornado e
        o ganho de remocao do cliente. Caso contrario, retorna o custo incremental
        de inserir o cliente naquela posicao, descontando a aresta substituida.
        """
        depot, clientes = rota
        if posicao < 0 or posicao > len(clientes):
            raise IndexError(f"Posicao de insercao invalida: {posicao}")

        if posicao < len(clientes) and clientes[posicao] == cliente_id:
            anterior = clientes[posicao - 1] if posicao > 0 else None
            proximo = clientes[posicao + 1] if posicao + 1 < len(clientes) else None
            return (
                self.calcular_distancia(anterior, cliente_id, depot)
                + self.calcular_distancia(cliente_id, proximo, depot)
                - self.calcular_distancia(anterior, proximo, depot)
            )

        anterior = clientes[posicao - 1] if posicao > 0 else None
        proximo = clientes[posicao] if posicao < len(clientes) else None
        custo_antes = self.calcular_distancia(anterior, proximo, depot)
        custo_depois = (
            self.calcular_distancia(anterior, cliente_id, depot)
            + self.calcular_distancia(cliente_id, proximo, depot)
        )
        return custo_depois - custo_antes

    def calcular_delta_two_opt(self, rota: Tuple[int, List[str]], i: int, j: int) -> float:
        """Retorna a variacao de custo ao inverter o trecho ``i..j`` da rota."""
        depot, clientes = rota
        if i == 0:
            A = None
            B = clientes[0]
        else:
            A = clientes[i - 1]
            B = clientes[i]
        C = clientes[j]
        D = None if j == len(clientes) - 1 else clientes[j + 1]
        custo_antes = self.calcular_distancia(A, B, depot) + self.calcular_distancia(C, D, depot)
        custo_depois = self.calcular_distancia(A, C, depot) + self.calcular_distancia(B, D, depot)
        return custo_depois - custo_antes

    def calcular_distancias_por_rota(self, solucao: List[Tuple[int, List[str]]]) -> List[float]:
        """Retorna a distancia individual de cada rota da solucao."""
        return [self._calcular_distancia_rota(rota) for rota in solucao]

    def calcular_tempos_por_rota(self, solucao: List[Tuple[int, List[str]]]) -> List[float]:
        """Calcula duracao bruta por rota sem ajuste de espera por janela."""
        tempos = []
        for rota in solucao:
            depot, clientes = rota
            tempo = 0.0
            if clientes:
                idx_first = self.problema_vrp.get_global_index_cliente(clientes[0])
                tempo += self.problema_vrp.tempos_viagem[depot][idx_first]
                idx_cliente = self.problema_vrp.id_para_indice_clientes.get(clientes[0])
                tempo += self.problema_vrp.tempos_servico[idx_cliente]
                for i in range(1, len(clientes)):
                    idx_prev = self.problema_vrp.get_global_index_cliente(clientes[i-1])
                    idx_curr = self.problema_vrp.get_global_index_cliente(clientes[i])
                    tempo += self.problema_vrp.tempos_viagem[idx_prev][idx_curr]
                    idx_cliente = self.problema_vrp.id_para_indice_clientes.get(clientes[i])
                    tempo += self.problema_vrp.tempos_servico[idx_cliente]
                idx_last = self.problema_vrp.get_global_index_cliente(clientes[-1])
                tempo += self.problema_vrp.tempos_viagem[idx_last][depot]
            tempos.append(tempo)
        return tempos

    def calcular_demanda_total_por_rota(self, solucao: List[Tuple[int, List[str]]]) -> List[int]:
        """Retorna a carga total coletada em cada rota."""
        demandas = []
        for rota in solucao:
            _, clientes = rota
            total = sum(self.problema_vrp.demandas[self.problema_vrp.id_para_indice_clientes.get(cid)]
                        for cid in clientes)
            demandas.append(total)
        return demandas

    def calcular_tempos_por_rota_coerente(self, solucao):
        """Calcula duracao por rota respeitando janelas de tempo e retorno.

        Rotas inviaveis recebem ``float('inf')`` para que relatorios possam
        sinalizar o problema sem quebrar a persistencia do arquivo.
        """
        tempos = []
        for depot, clientes in solucao:
            if not clientes:
                tempos.append(0.0)
                continue
            arr = self.problema_vrp.calcular_arrival_times_completo((depot, clientes))
            if arr is None:
                # marca como inviÃ¡vel com um sentinel (ou recompute)
                tempos.append(float('inf'))
                continue
            # tempo final = arrival(last) + service(last) + retorno
            idx_last = self.problema_vrp.id_para_indice_clientes[clientes[-1]]
            t_final = arr[-1] + self.problema_vrp.tempos_servico[idx_last]
            t_final += self.problema_vrp.tempos_viagem[self.problema_vrp.get_global_index_cliente(clientes[-1]), depot]
            tempos.append(t_final)
        return tempos

# ---------------------------
# Classes de Apoio, HeurÃ­sticas e DQN
# ---------------------------

__all__ = ["CalculadorDeCustos"]
