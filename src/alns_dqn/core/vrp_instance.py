"""Modelo de instância VRP com janelas de tempo e depósitos.

Define estrutura de dados da instância, verificações de viabilidade, tempos de chegada,
métricas de vizinhança e utilidades de visualização."""

from __future__ import annotations

from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

from ..config import (
    DEFAULT_PRECOMPUTE_KNN,
    FATOR_CONVERSAO_TEMPO,
    SEED,
    VRP_CONSIDERAR_RETORNO_DEFAULT,
    VRP_PLOT_SHOW_DEFAULT,
    VRP_TEMPO_MAXIMO_ROTA_INF,
)
class VRP_instance:
    """Representacao normalizada de um problema VRP com janelas de tempo.

    Guarda dados de clientes/depositos, matriz de distancias, tempos de viagem e
    utilitarios de viabilidade. Os operadores do ALNS consomem esta classe como
    fonte unica de indices, demandas, janelas e informacoes espaciais.
    """

    def __init__(self,
                 num_clientes: int,
                 num_depositos: int,
                 capacidade_veiculo: int,
                 posicoes_clientes: List[Tuple[float, float]],
                 demandas: List[int],
                 janelas_tempo: List[Tuple[float, float]],
                 tempos_servico: List[float],
                 posicoes_depositos: List[Tuple[float, float]],
                 seed: int = SEED,
                 ids_clientes: Optional[List[str]] = None,
                 ids_depositos: Optional[List[str]] = None,
                 tempo_maximo_rota: float = VRP_TEMPO_MAXIMO_ROTA_INF,
                 distancias_override: Optional[np.ndarray] = None):
        """Cria uma instancia VRP normalizada para os operadores ALNS.

        A classe trabalha com uma convencao de indices globais em que os depositos
        ocupam as primeiras posicoes da matriz de distancias e os clientes aparecem
        em seguida. As listas de demanda, janela e servico permanecem indexadas
        apenas por cliente.

        Args:
            num_clientes: Quantidade de clientes atendidos pela instancia.
            num_depositos: Quantidade de depositos disponiveis.
            capacidade_veiculo: Capacidade maxima de carga por rota.
            posicoes_clientes: Coordenadas 2D dos clientes.
            demandas: Demanda de cada cliente, na mesma ordem de ``ids_clientes``.
            janelas_tempo: Pares ``(inicio, fim)`` aceitos para chegada em cada cliente.
            tempos_servico: Tempo gasto no atendimento de cada cliente.
            posicoes_depositos: Coordenadas 2D dos depositos.
            seed: Semente usada para manter comportamento reprodutivel em rotinas auxiliares.
            ids_clientes: Identificadores externos dos clientes; gerados se omitidos.
            ids_depositos: Identificadores externos dos depositos; gerados se omitidos.
            tempo_maximo_rota: Limite de duracao total da rota, incluindo retorno.
            distancias_override: Matriz de distancias precomputada para formatos EXPLICIT.
        """
        np.random.seed(seed)
        if not (len(posicoes_clientes) == num_clientes == len(demandas) == len(janelas_tempo) == len(tempos_servico)):
            raise ValueError("O nÃºmero de clientes nÃ£o corresponde ao tamanho das listas.")
        if len(posicoes_depositos) != num_depositos:
            raise ValueError("O nÃºmero de depÃ³sitos nÃ£o corresponde ao tamanho da lista de posiÃ§Ãµes.")
        for janela in janelas_tempo:
            if not (isinstance(janela, (list, tuple)) and len(janela) == 2):
                raise ValueError("Cada janela de tempo deve ter 2 elementos.")
            if janela[0] >= janela[1]:
                raise ValueError("O inÃ­cio da janela deve ser menor que o fim.")
        if ids_clientes is None:
            ids_clientes = [f'cliente_{i}' for i in range(num_clientes)]
        if ids_depositos is None:
            ids_depositos = [f'deposito_{i}' for i in range(num_depositos)]
        self.id_para_indice_clientes = {id_cliente: i for i, id_cliente in enumerate(ids_clientes)}
        self.id_para_indice_depositos = {id_deposito: i for i, id_deposito in enumerate(ids_depositos)}
        self.num_clientes = num_clientes
        self.num_depositos = num_depositos
        self.capacidade_veiculo = capacidade_veiculo
        self.posicoes_clientes = np.array(posicoes_clientes)
        self.posicoes_depositos = np.array(posicoes_depositos)
        self.demandas = demandas
        self.janelas_tempo = janelas_tempo
        self.tempos_servico = tempos_servico
        self.tempo_maximo_rota = tempo_maximo_rota
        self.todas_posicoes = np.vstack([self.posicoes_depositos, self.posicoes_clientes])
        expected_n = self.num_depositos + self.num_clientes
        if distancias_override is not None:
            dist = np.asarray(distancias_override, dtype=float)
            if dist.shape != (expected_n, expected_n):
                raise ValueError(
                    "Matriz de distancias override com dimensao invalida: "
                    f"{dist.shape}, esperado {(expected_n, expected_n)}."
                )
            self.distancias = dist
        else:
            self.distancias = self.calcular_matriz_distancias(self.todas_posicoes)
        self.tempos_viagem = self.distancias / FATOR_CONVERSAO_TEMPO
        self.distancias_depositos = self.distancias[:self.num_depositos, self.num_depositos:]
        self.ids_clientes = ids_clientes
        self.ids_depositos = ids_depositos

    
    def calcular_matriz_distancias(self, posicoes: np.ndarray) -> np.ndarray:
        """Calcula a matriz euclidiana par-a-par para depositos e clientes."""
        return cdist(posicoes, posicoes, metric='euclidean')
    
    def get_global_index_cliente(self, cliente_id: str) -> int:
        """Converte o id de cliente para o indice global da matriz de distancias."""
        local_index = self.id_para_indice_clientes.get(cliente_id)
        if local_index is None:
            raise ValueError(f"Cliente {cliente_id} nÃ£o encontrado!")
        return self.num_depositos + local_index
    
    def ajustar_tempo_conforme_janela(self, tempo_chegada: float, cliente_id: str) -> Optional[float]:
        """Aplica espera por abertura da janela ou rejeita chegada atrasada.

        Returns:
            O tempo efetivo de inicio de atendimento, ou ``None`` quando a chegada
            ultrapassa o fim da janela de tempo do cliente.
        """
        idx = self.id_para_indice_clientes.get(cliente_id)
        if idx is None:
            raise ValueError(f"Cliente {cliente_id} nÃ£o encontrado!")
        janela_inicio, janela_fim = self.janelas_tempo[idx]
        if tempo_chegada < janela_inicio:
            return janela_inicio
        elif tempo_chegada > janela_fim:
            return None
        else:
            return tempo_chegada

    def verificar_viabilidade_rota(
        self,
        rota: Tuple[int, List[str]],
        considerar_retorno: bool = VRP_CONSIDERAR_RETORNO_DEFAULT,
    ) -> bool:
        """Verifica capacidade, janelas de tempo e duracao maxima de uma rota.

        A simulacao considera deslocamento a partir do deposito da rota, espera
        quando o veiculo chega antes da abertura da janela, tempo de servico em
        cada cliente e, opcionalmente, o retorno ao deposito.
        """
        depot, clientes = rota
        if not clientes:
            return True
        carga_total = 0
        tempo_atual = 0.0
        current_index = depot
        for cliente_id in clientes:
            client_global_index = self.get_global_index_cliente(cliente_id)
            travel_time = self.tempos_viagem[current_index, client_global_index]
            tempo_atual += travel_time
            tempo_ajustado = self.ajustar_tempo_conforme_janela(tempo_atual, cliente_id)
            if tempo_ajustado is None:
                return False
            tempo_atual = tempo_ajustado
            idx_cliente = self.id_para_indice_clientes[cliente_id]
            tempo_atual += self.tempos_servico[idx_cliente]
            carga_total += self.demandas[idx_cliente]
            if carga_total > self.capacidade_veiculo:
                return False
            current_index = client_global_index
        if considerar_retorno:
            travel_time_retorno = self.tempos_viagem[current_index, depot]
            tempo_atual += travel_time_retorno
        return tempo_atual <= self.tempo_maximo_rota

    def selecionar_deposito_mais_proximo(self, cliente_id: str) -> int:
        """Retorna o indice do deposito com menor distancia ao cliente informado."""
        global_index = self.get_global_index_cliente(cliente_id)
        cliente_idx_local = global_index - self.num_depositos
        distancias = self.distancias_depositos[:, cliente_idx_local]
        return int(np.argmin(distancias))
    
    def plotar_rotas(self, show: bool = VRP_PLOT_SHOW_DEFAULT, ax=None) -> None:
        """Desenha a distribuicao espacial de depositos e clientes.

        O metodo e usado como inspecao visual da instancia, nao como plot das
        rotas finais. Quando ``ax`` e informado, desenha no eixo existente.
        """
        fig, ax = plt.subplots(figsize=(8, 8)) if ax is None else (ax.figure, ax)

        ax.scatter(self.posicoes_clientes[:, 0], self.posicoes_clientes[:, 1],
                c='blue', label='Clientes', marker='o', alpha=0.6)
        ax.scatter(self.posicoes_depositos[:, 0], self.posicoes_depositos[:, 1],
                c='red', label='DepÃ³sitos', marker='s', edgecolors='black')

        for i, (x, y) in enumerate(self.posicoes_clientes):
            ax.text(x, y, f'C{i}', fontsize=9, ha='right')
        for i, (x, y) in enumerate(self.posicoes_depositos):
            ax.text(x, y, f'D{i+1}', fontsize=9, ha='left', fontweight='bold')

        ax.set_title('DistribuiÃ§Ã£o de Clientes e DepÃ³sitos')
        ax.set_xlabel('Coordenada X')
        ax.set_ylabel('Coordenada Y')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)

        if show:
            plt.show()

        
    def calcular_arrival_times_completo(self,
                                        rota: Tuple[int, List[str]],
                                        considerar_retorno: bool = VRP_CONSIDERAR_RETORNO_DEFAULT) -> Optional[List[float]]:
        """Calcula tempos de chegada viaveis para todos os clientes da rota.

        Returns:
            Lista de tempos ajustados por espera, alinhada aos clientes da rota.
            Retorna ``None`` se alguma janela, capacidade ou limite de rota for
            violado.
        """
        depot, clientes = rota
        if not clientes:
            return []
        arrival_times = [0.0] * len(clientes)
        primeiro_cliente = clientes[0]
        travel_time = self.tempos_viagem[depot, self.get_global_index_cliente(primeiro_cliente)]
        t_ajust = self.ajustar_tempo_conforme_janela(travel_time, primeiro_cliente)
        if t_ajust is None:
            return None
        arrival_times[0] = t_ajust
        for i in range(1, len(clientes)):
            anterior = clientes[i-1]
            atual = clientes[i]
            idx_ant = self.id_para_indice_clientes[anterior]
            tempo_saida_ant = arrival_times[i-1] + self.tempos_servico[idx_ant]
            travel_time = self.tempos_viagem[self.get_global_index_cliente(anterior),
                                             self.get_global_index_cliente(atual)]
            tempo_cheg = tempo_saida_ant + travel_time
            t_ajust = self.ajustar_tempo_conforme_janela(tempo_cheg, atual)
            if t_ajust is None:
                return None
            arrival_times[i] = t_ajust
        carga_total = 0
        for c in clientes:
            idx_c = self.id_para_indice_clientes[c]
            carga_total += self.demandas[idx_c]
            if carga_total > self.capacidade_veiculo:
                return None
        if considerar_retorno:
            ultimo = clientes[-1]
            idx_ult = self.id_para_indice_clientes[ultimo]
            tempo_final = arrival_times[-1] + self.tempos_servico[idx_ult]
            tempo_final += self.tempos_viagem[self.get_global_index_cliente(ultimo), depot]
            if tempo_final > self.tempo_maximo_rota:
                return None
        return arrival_times

    def _recalcular_arrival_times_parcial(self, depot: int, clientes: List[str], arrival_times: List[float], start_index: int) -> bool:
        """Atualiza tempos de chegada apos uma alteracao local na rota.

        Reaproveita os tempos anteriores ate ``start_index - 1`` e recalcula o
        restante, permitindo que 2-opt/3-opt validem candidatos sem reconstruir
        toda a estrutura quando isso nao e necessario.
        """
        if not clientes:
            return True
        if start_index <= 0:
            new_times = self.calcular_arrival_times_completo((depot, clientes))
            if new_times is None:
                return False
            for i in range(len(new_times)):
                arrival_times[i] = new_times[i]
            return True
        else:
            for k in range(start_index, len(clientes)):
                if k == 0:
                    c0 = clientes[0]
                    travel_time = self.tempos_viagem[depot, self.get_global_index_cliente(c0)]
                    t_ajust = self.ajustar_tempo_conforme_janela(travel_time, c0)
                    if t_ajust is None:
                        return False
                    arrival_times[0] = t_ajust
                else:
                    anterior = clientes[k-1]
                    atual = clientes[k]
                    idx_ant = self.id_para_indice_clientes[anterior]
                    tempo_saida_ant = arrival_times[k-1] + self.tempos_servico[idx_ant]
                    travel_time = self.tempos_viagem[self.get_global_index_cliente(anterior),
                                                     self.get_global_index_cliente(atual)]
                    t_ajust = self.ajustar_tempo_conforme_janela(tempo_saida_ant + travel_time, atual)
                    if t_ajust is None:
                        return False
                    arrival_times[k] = t_ajust
            return True
        
    def precompute_knn(self, k: int = DEFAULT_PRECOMPUTE_KNN) -> None:
        """
        PrÃ©-computa a lista de K vizinhos mais prÃ³ximos (apenas entre clientes).
        Cria:
        - self.knn_idx[i]   -> lista de Ã­ndices (0..num_clientes-1) dos k vizinhos do cliente i
        - self.knn_ids[cid] -> lista de ids dos k vizinhos do cliente 'cid'
        - self.knn_sets[cid]-> set(ids) para membership O(1)
        """
        self.knn_k = k
        n = self.num_clientes
        if n <= 1:
            self.knn_idx = []
            self.knn_ids = {}
            self.knn_sets = {}
            return

        # bloco cliente-cliente da matriz de distÃ¢ncias (ignora depÃ³sitos)
        cm = self.distancias[self.num_depositos:, self.num_depositos:]

        k_eff = max(1, min(k, n - 1))
        self.knn_idx = []
        for i in range(n):
            order = np.argsort(cm[i])           # do mais perto pro mais longe (inclui i)
            order = [int(j) for j in order if j != i][:k_eff]
            self.knn_idx.append(order)

        self.knn_ids = {}
        self.knn_sets = {}
        for i, cid in enumerate(self.ids_clientes):
            viz_ids = [self.ids_clientes[j] for j in self.knn_idx[i]]
            self.knn_ids[cid] = viz_ids
            self.knn_sets[cid] = set(viz_ids)


# ============================
# Classe CalculadorDeCustos
# ============================

__all__ = ["VRP_instance"]
