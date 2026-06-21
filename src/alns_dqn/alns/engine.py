"""Engine principal do ALNS integrado com heurísticas e DQN.

Implementa o ciclo ALNS, aceitação SA, busca local, instrumentação de execução,
treinamento/teste com DQN e funções de entrada de execução."""

from __future__ import annotations

import copy
import csv
import json
import logging
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..config import (
    ALNS_APOIO_GAMMA_GROWTH_FACTOR,
    ALNS_APOIO_GAMMA_STAGNATION_LIMIT,
    ALNS_BUSCA_LOCAL_USE_3OPT_DEFAULT,
    ALNS_DEFAULT_USE_3OPT,
    ALNS_DEFAULT_USE_DQN,
    ALNS_GAMMA_DECAY_ON_IMPROVEMENT,
    ALNS_GAMMA_GROWTH_ON_NO_IMPROVEMENT,
    ALNS_GAMMA_INIT_RATIO,
    ALNS_GAMMA_MAX_RATIO,
    ALNS_GAMMA_MIN_RATIO,
    ALNS_INIT_STATE_DIM,
    ALNS_NUM_ITERACOES_MAIN,
    ALNS_OR_OPT_MAX_CHAIN,
    ALNS_PAIR_SCORE_OMEGA,
    ALNS_PAIR_SELECTION_TAU,
    ALNS_PAIR_WEIGHT_NONUSE_BETA,
    ALNS_PAIR_WEIGHT_RHO,
    ALNS_PHI,
    ALNS_REHEAT_FACTOR_DEFAULT,
    ALNS_REHEAT_FACTOR_RESTART,
    ALNS_ROLLOUT_DISABLE_N_CLIENTS,
    ALNS_ROLLOUT_ENABLE,
    ALNS_ROLLOUT_TOP_K,
    ALNS_SET_MODO_TREINO_SEM_SA_DEFAULT,
    ALNS_STATE_DIM_DQN,
    ALNS_STATE_DIM_MAIN,
    ALNS_STEPS_SEM_MELHORIA_EP,
    ALNS_TESTE_EPISODIOS_MAIN,
    ALNS_TREINO_EPISODIOS_MAIN,
    ALNS_TREINO_MAX_STEPS_MAIN,
    DEFAULT_CAPACIDADE_VEICULO,
    DEFAULT_GAMMA_BASE,
    DEFAULT_NUM_CLIENTES,
    DEFAULT_NUM_DEPOSITOS,
    DEFAULT_TEMPO_MAXIMO_ROTA,
    DQN_TRAINER_BATCH_SIZE,
    DQN_TRAINER_BUFFER_CAPACITY,
    DQN_CONFIDENCE_GATE_ENABLE,
    DQN_CONFIDENCE_GATE_MIN_EPISODE,
    DQN_CONFIDENCE_GATE_THRESHOLD,
    DQN_POLICY_MODE,
    DQN_REPLAY_MIN_PER_STRATUM,
    DQN_REPLAY_STRATIFIED,
    DQN_TRAINER_GAMMA,
    DQN_TRAINER_LR_PARAM,
    DQN_TRAINER_TARGET_UPDATE_FREQ,
    FATOR_RESFRIAMENTO,
    ITERACOES_SEM_MELHORIA_LIMIT,
    LIMIAR_TEMPERATURA,
    LOCAL_SEARCH_ADAPTIVE_ENABLE,
    LOCAL_SEARCH_ADAPTIVE_N_LARGE,
    LOCAL_SEARCH_ADAPTIVE_N_XL,
    LARGE_INSTANCE_DISABLE_3OPT_N,
    LARGE_INSTANCE_FAST_MODE,
    LARGE_INSTANCE_FORCE_LOCAL_SEARCH_EVERY,
    LARGE_INSTANCE_SKIP_LOCAL_SEARCH_ENABLE,
    LARGE_INSTANCE_SKIP_LOCAL_SEARCH_N,
    LARGE_INSTANCE_SKIP_LOCAL_SEARCH_WORSE_RATIO,
    LARGE_INSTANCE_WARM_START_MIN_N,
    LOCAL_SEARCH_MAX_GLOBAL_ITERS_LARGE,
    LOCAL_SEARCH_MAX_GLOBAL_ITERS_XL,
    LOCAL_SEARCH_MAX_GLOBAL_ITERS,
    LOCAL_SEARCH_THREE_OPT_MAX_ITER_LARGE,
    LOCAL_SEARCH_THREE_OPT_MAX_ITER_XL,
    LOCAL_SEARCH_THREE_OPT_MAX_ROUTE_SIZE_LARGE,
    LOCAL_SEARCH_THREE_OPT_MAX_ROUTE_SIZE_XL,
    LOCAL_SEARCH_THREE_OPT_MAX_ROUTE_SIZE,
    LOCAL_SEARCH_THREE_OPT_MAX_ITER,
    LOCAL_SEARCH_TWO_OPT_MAX_ITER_LARGE,
    LOCAL_SEARCH_TWO_OPT_MAX_ITER_XL,
    LOCAL_SEARCH_TWO_OPT_MAX_ITER,
    SINGLE_RUN_RESULT_PATH,
    TAXA_REINICIALIZACAO,
    TEMPERATURA_INICIAL,
)
from ..core.costs import CalculadorDeCustos
from ..core.vrp_instance import VRP_instance
from ..factory.heuristics_factory import build_heuristics
from ..heuristics.destroy import HeuristicasDestrutivas
from ..heuristics.repair_insert import HeuristicasConstrutivas
from ..io.instance_factory import main_instance
from ..io.results import salvar_resultados
from ..io.solution_reader import avaliar_solucao_referencia, ler_solucao_sol
from ..rl.dqn import DQNTester, DQNTrainer
from ..seeds import set_global_determinism
from .initial_solution import gerar_solucao_sweep, reparar_solucao_inicial

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

set_global_determinism()
def calcular_recompensa(custo_atual: float, novo_custo: float, melhor_custo: float) -> float:
    """
    1) ganho relativo do passo (clipped)
    2) bÃ´nus por ACCEPT
    3) bÃ´nus por bater best_so_far substancialmente
    4) leve shaping pela distÃ¢ncia ao best (encoraja perseguir o Ã³timo)
    """
    if custo_atual <= 0 or not np.isfinite(custo_atual) or not np.isfinite(novo_custo):
        return 0.0
    delta_rel = (custo_atual - novo_custo) / (custo_atual + 1e-9)  # >0 se melhorou
    base = float(np.clip(delta_rel, -0.3, 0.3))
    gap = (novo_custo - melhor_custo) / (melhor_custo + 1e-9)      # >=0
    shaping = -0.05 * gap                                          # puxa para o best
    return float(np.clip(base + shaping, -0.5, 0.5))


# ============================
# FunÃ§Ã£o para ler instÃ¢ncia de arquivo (global)
# ============================

class ApoioALNS:
    """Servico auxiliar usado por heuristicas para validar insercoes.

    Mantem referencias ao problema e ao calculador de custos, alem de um controle
    simples de ``gamma`` para rotinas legadas. A classe existe para que operadores
    de reparo possam checar capacidade e janelas sem depender da instancia ALNS
    completa.
    """

    def __init__(self, problema_vrp: VRP_instance, calculador_de_costos: CalculadorDeCustos, parametros: Dict[str, Any]) -> None:
        """Agrupa verificacoes e parametros compartilhados pelos operadores.

        O objeto evita acoplamento direto das heuristicas construtivas e
        destrutivas com a classe ``ALNS`` completa, expondo apenas custo,
        viabilidade e controle simples de ``gamma``.
        """
        self.problema_vrp = problema_vrp
        self.calculador_de_costos = calculador_de_costos
        self.gamma_base: float = parametros.get("gamma_base", DEFAULT_GAMMA_BASE)
        self.gamma: int = int(self.gamma_base * problema_vrp.num_clientes)
        self.iteracoes_sem_melhoria: int = 0
        self.melhor_custo: float = float('inf')
        self.parametros: Dict[str, Any] = parametros

    def ajustar_gamma(self) -> None:
        """
        Ajusta o `gamma` após estagnação de melhoria.

        Mantém a lógica original do módulo legado usando parâmetros
        centralizados em `config.py`.
        """
        if self.iteracoes_sem_melhoria > ALNS_APOIO_GAMMA_STAGNATION_LIMIT:
            self.gamma = min(
                int(self.gamma * ALNS_APOIO_GAMMA_GROWTH_FACTOR),
                self.problema_vrp.num_clientes,
            )
            self.iteracoes_sem_melhoria = 0


    def verificar_demanda(self, rota: Tuple[int, List[str]], cliente_id: str) -> bool:
        """Confere se inserir ``cliente_id`` manteria a rota dentro da capacidade."""
        _, clientes = rota
        demanda_total = sum(self.problema_vrp.demandas[self.problema_vrp.id_para_indice_clientes.get(cid)]
                             for cid in clientes)
        indice = self.problema_vrp.id_para_indice_clientes.get(cliente_id)
        demanda_cliente = self.problema_vrp.demandas[indice]
        return (demanda_total + demanda_cliente) <= self.problema_vrp.capacidade_veiculo

    def verificar_janela_tempo(self, rota, cliente_id, posicao):
        """Confere se inserir o cliente na posicao preserva as janelas de tempo."""
        depot, clientes = rota
        rota_tmp = clientes[:posicao] + [cliente_id] + clientes[posicao:]
        arr = self.problema_vrp.calcular_arrival_times_completo((depot, rota_tmp), considerar_retorno=False)
        return arr is not None

    def verifica_insercao(self, cliente_id: str, rota: Tuple[int, List[str]], posicao: int) -> bool:
        """Valida simultaneamente capacidade e janela para uma insercao candidata."""
        return self.verificar_demanda(rota, cliente_id) and self.verificar_janela_tempo(rota, cliente_id, posicao)

    def executar_iteracao(self, solucao_atual: List[Tuple[int, List[str]]], heuristicas_destrutivas: List[Any]) -> List[Tuple[int, List[str]]]:
        """Executa uma iteracao auxiliar de destroy/repair sem o ciclo ALNS completo."""
        heuristica = np.random.choice(heuristicas_destrutivas)
        solucao_destruida, clientes_removidos = heuristica.destruir(solucao_atual, self.gamma)
        solucao_reconstruida = heuristica.reconstruir_por_insercao_gulosa(solucao_destruida, clientes_removidos)
        custo_atual = self.calculador_de_costos.calcular_custo_total(solucao_reconstruida)
        if custo_atual < self.melhor_custo:
            self.melhor_custo = custo_atual
            self.iteracoes_sem_melhoria = 0
        else:
            self.iteracoes_sem_melhoria += 1
        self.ajustar_gamma()
        return solucao_reconstruida


class ALNS:
    """Motor Adaptive Large Neighborhood Search com selecao ALNS ou DQN.

    A classe concentra estado da solucao atual, melhor solucao global, pesos dos
    pares de operadores, temperatura de Simulated Annealing, busca local e a
    integracao opcional com o agente DQN para escolha de heuristicas.
    """

    def __init__(self,
                 problema_vrp: VRP_instance,
                 calculador_de_costos: CalculadorDeCustos,
                 heuristicas_destrutivas: List[Any],
                 heuristicas_construtivas: List[Any],
                 num_iteracoes: int,
                 use_3opt: bool = ALNS_DEFAULT_USE_3OPT,
                 use_dqn: bool = ALNS_DEFAULT_USE_DQN,
                 state_dim: int = ALNS_INIT_STATE_DIM,
                 action_dim: Optional[int] = None,
                 phi: int = ALNS_PHI,
                 dqn_policy_mode: Optional[str] = None,
                 dqn_replay_stratified: Optional[bool] = None,
                 dqn_replay_min_per_stratum: Optional[int] = None,
                 dqn_confidence_gate_enable: Optional[bool] = None,
                 dqn_confidence_gate_threshold: Optional[float] = None,
                 dqn_confidence_gate_min_episode: Optional[int] = None):

        """Inicializa estado, operadores, busca local e agente DQN opcional.

        A construcao gera uma solucao inicial por sweep, repara inviabilidades,
        prepara os pares destrutivo/construtivo usados pela roleta ALNS e cria
        o treinador DQN quando ``use_dqn`` esta ativo.
        """
        self.problema_vrp = problema_vrp
        self.calculador_de_costos = calculador_de_costos
        self.num_iteracoes = num_iteracoes
        self.use_3opt = use_3opt
        self.use_dqn = use_dqn

        # Operadores e pares (destrutiva, construtiva)
        self.destroy_ops: List[Any] = list(heuristicas_destrutivas)
        self.repair_ops: List[Any] = list(heuristicas_construtivas)
        self.num_destroy_ops = len(self.destroy_ops)
        self.num_repair_ops = len(self.repair_ops)
        self.pairs: List[Tuple[Any, Any]] = [(d, c) for d in self.destroy_ops for c in self.repair_ops]
        self.pair_weights = [1.0] * len(self.pairs)
        self.uso_pairs = {(d.nome, c.nome): 0 for d, c in self.pairs}
        self.nonuse_beta = ALNS_PAIR_WEIGHT_NONUSE_BETA
        self.seg_used    = [0] * len(self.pairs)  # conta usos por par dentro do segmento

        # Configuracao DQN/ablation
        self.dqn_policy_mode = str(dqn_policy_mode or DQN_POLICY_MODE).strip().lower()
        self.dqn_replay_stratified = (
            DQN_REPLAY_STRATIFIED if dqn_replay_stratified is None else bool(dqn_replay_stratified)
        )
        self.dqn_replay_min_per_stratum = int(
            DQN_REPLAY_MIN_PER_STRATUM
            if dqn_replay_min_per_stratum is None
            else max(1, int(dqn_replay_min_per_stratum))
        )
        self.dqn_confidence_gate_enable = (
            DQN_CONFIDENCE_GATE_ENABLE
            if dqn_confidence_gate_enable is None
            else bool(dqn_confidence_gate_enable)
        )
        self.dqn_confidence_gate_threshold = float(
            DQN_CONFIDENCE_GATE_THRESHOLD
            if dqn_confidence_gate_threshold is None
            else dqn_confidence_gate_threshold
        )
        self.dqn_confidence_gate_min_episode = int(
            DQN_CONFIDENCE_GATE_MIN_EPISODE
            if dqn_confidence_gate_min_episode is None
            else dqn_confidence_gate_min_episode
        )
        self.training_episode_index = 0


        # Controle de segmentos (ALNS clÃ¡ssico)
        self.phi = phi
        self.segment_counter = 0
        self.seg_best   = [0] * len(self.pairs)  # encontrou melhor global
        self.seg_better = [0] * len(self.pairs)  # aceitou e melhorou
        self.seg_worse  = [0] * len(self.pairs)  # aceitou piorando
        self.omega = ALNS_PAIR_SCORE_OMEGA       # (global_best, accepted_better, accepted_worse)
        self.rho   = ALNS_PAIR_WEIGHT_RHO        # inÃ©rcia dos pesos

        # Estado inicial
        self.solucao_atual = gerar_solucao_sweep(problema_vrp)
        # usar a primeira heurÃ­stica construtiva passada (jÃ¡ configurada corretamente)
        construtor_inicial = heuristicas_construtivas[0]
        self.solucao_atual = reparar_solucao_inicial(self.problema_vrp,
                                                    construtor_inicial,
                                                    self.solucao_atual)
        self.melhor_solucao = self.solucao_atual
        self.melhor_custo   = self.calculador_de_costos.calcular_custo_total(self.solucao_atual)


        # Temperatura (SA)
        self.temperatura         = TEMPERATURA_INICIAL
        self.fator_resfriamento  = FATOR_RESFRIAMENTO
        self.iteracoes_sem_melhoria = 0
        # Ajusta o limite para que a reinicializacao possa atuar em execucoes curtas.
        self.limite_sem_melhoria = min(
            ITERACOES_SEM_MELHORIA_LIMIT,
            max(5, self.num_iteracoes // 2),
        )
        # Ativa parada por temperatura apenas se o limiar for alcancavel no horizonte.
        temp_final_prevista = TEMPERATURA_INICIAL * (
            self.fator_resfriamento ** max(1, self.num_iteracoes)
        )
        self.parada_temperatura_ativa = temp_final_prevista <= LIMIAR_TEMPERATURA
        if not self.parada_temperatura_ativa:
            logger.debug(
                "Parada por temperatura desativada: T_final_prevista=%.6f > limiar=%.6f",
                temp_final_prevista,
                LIMIAR_TEMPERATURA,
            )

        # Gamma adaptativo
        self.gamma     = int(ALNS_GAMMA_INIT_RATIO * self.problema_vrp.num_clientes)
        self.gamma_min = max(1, int(ALNS_GAMMA_MIN_RATIO * self.problema_vrp.num_clientes))
        self.gamma_max = int(ALNS_GAMMA_MAX_RATIO * self.problema_vrp.num_clientes)

        # referÃªncia para normalizaÃ§Ã£o do estado
        self.custo_ref = max(1.0, self.melhor_custo)

        # flags/contadores do modo de treino do DQN
        self.modo_treino = False
        self.treino_fix_gamma = None     # p.ex., int(0.25 * num_clientes)
        self.treino_sem_SA = False       # se True, nÃ£o aceita pioras no treino
        self.steps_sem_melhoria_ep = 0
        self.limite_sem_melhoria_ep = ALNS_STEPS_SEM_MELHORIA_EP

        self.tau_select = ALNS_PAIR_SELECTION_TAU

        self.iter_history = []  # lista de dicts por iteraÃ§Ã£o
        self.accept_counts = {"better": 0, "worse": 0, "rejected": 0}
        self.exec_start_time = None
        self._local_search_decision_counter = 0
        self.state_dim = int(state_dim)

        estado_inicial = self.extrair_estado()
        state_dim_real = int(np.asarray(estado_inicial).shape[0])
        if self.state_dim != state_dim_real:
            logger.warning(
                "state_dim=%d difere de extrair_estado()=%d; usando %d.",
                self.state_dim,
                state_dim_real,
                state_dim_real,
            )
            self.state_dim = state_dim_real

        # DQN (opcional)
        if use_dqn:
            trainer_action_dim = int(action_dim if action_dim is not None else len(self.pairs))
            self.dqn_trainer = DQNTrainer(
                state_dim=self.state_dim,
                action_dim=trainer_action_dim,
                lr=DQN_TRAINER_LR_PARAM,
                gamma=DQN_TRAINER_GAMMA,
                buffer_capacity=DQN_TRAINER_BUFFER_CAPACITY,
                batch_size=DQN_TRAINER_BATCH_SIZE,
                target_update_freq=DQN_TRAINER_TARGET_UPDATE_FREQ,
                policy_mode=self.dqn_policy_mode,
                num_destroy_ops=self.num_destroy_ops,
                num_repair_ops=self.num_repair_ops,
                replay_stratified=self.dqn_replay_stratified,
                replay_min_per_stratum=self.dqn_replay_min_per_stratum,
            )
            self.dqn_tester = DQNTester(self.dqn_trainer)


    def extrair_estado(self) -> np.ndarray:
        """Extrai o vetor de estado numerico consumido pelo DQN.

        O estado combina custo normalizado, numero de rotas, dispersao dos custos,
        temperatura, estagnacao, estatisticas espaciais, janelas de tempo, demanda
        media e razao atual de ``gamma``.
        """
        custo_total = self.calculador_de_costos.calcular_custo_total(self.solucao_atual)
        num_rotas = len(self.solucao_atual)
        custos_rotas = [self.calculador_de_costos._calcular_distancia_rota(rota) for rota in self.solucao_atual]
        media_custos = np.mean(custos_rotas) if custos_rotas else 0.0
        desvio_custos = np.std(custos_rotas) if custos_rotas else 0.0
        temp_normalizada = self.temperatura / TEMPERATURA_INICIAL
        it_sem_melhoria_normalizado = self.iteracoes_sem_melhoria / self.limite_sem_melhoria

        clientes_pos = self.problema_vrp.posicoes_clientes
        centroide = np.mean(clientes_pos, axis=0)
        std_clientes = np.std(clientes_pos, axis=0)

        janelas = np.array(self.problema_vrp.janelas_tempo, dtype=float)
        larguras_janela = janelas[:, 1] - janelas[:, 0]
        larguras_finitas = larguras_janela[np.isfinite(larguras_janela)]
        if larguras_finitas.size > 0:
            media_largura = float(np.mean(larguras_finitas))
            std_largura = float(np.std(larguras_finitas))
        else:
            media_largura = 0.0
            std_largura = 0.0

        demandas = np.array(self.problema_vrp.demandas, dtype=float)
        demanda_media = float(np.mean(demandas)) if demandas.size else 0.0

        gamma_ratio = self.gamma / max(1.0, self.problema_vrp.num_clientes)  # <<< NOVO

        base = max(1.0, self.custo_ref)
        estado = np.array([
            custo_total / base,
            num_rotas / max(1.0, self.problema_vrp.num_clientes),
            (media_custos / base) if base > 0 else 0.0,
            (desvio_custos / base) if base > 0 else 0.0,
            self.temperatura / max(TEMPERATURA_INICIAL, 1e-6),
            it_sem_melhoria_normalizado,
            centroide[0], centroide[1],
            std_clientes[0], std_clientes[1],
            media_largura, std_largura,
            demanda_media / max(1.0, float(np.max(demandas)) if demandas.size else 1.0),
            gamma_ratio,  # <<< NOVO
        ], dtype=float)
        estado = np.nan_to_num(estado, nan=0.0, posinf=1e6, neginf=-1e6)
        return estado.astype(np.float32, copy=False)


    def _sample_pair_index_roulette(self) -> int:
        """Amostra um indice de par com base nos pesos adaptativos da roleta."""
        self.pair_weights = [max(1e-9, float(w)) for w in self.pair_weights]
        probs = self._softmax(self.pair_weights)
        index_par = int(np.random.choice(len(self.pairs), p=probs))
        if hasattr(self, "tau_decay"):
            self.tau_select = max(self.tau_min, self.tau_select * self.tau_decay)
        return index_par

    def _pair_index_from_action(self, action: int | Tuple[int, int]) -> int:
        """Converte acao DQN (par ou tupla) para indice linear de par."""
        if isinstance(action, tuple):
            if len(action) != 2:
                raise ValueError(f"Acao two_head invalida: {action}")
            d_idx = int(action[0])
            r_idx = int(action[1])
            if d_idx < 0 or d_idx >= self.num_destroy_ops:
                raise IndexError(f"destroy_idx fora do intervalo: {d_idx}")
            if r_idx < 0 or r_idx >= self.num_repair_ops:
                raise IndexError(f"repair_idx fora do intervalo: {r_idx}")
            return d_idx * self.num_repair_ops + r_idx

        idx = int(action)
        if idx < 0 or idx >= len(self.pairs):
            raise IndexError(f"indice de acao fora do intervalo: {idx}")
        return idx

    def _action_from_pair_index(self, pair_idx: int) -> int | Tuple[int, int]:
        """Converte indice linear de par para formato esperado pela politica DQN."""
        idx = int(pair_idx)
        if self.dqn_policy_mode == "two_head":
            d_idx = idx // self.num_repair_ops
            r_idx = idx % self.num_repair_ops
            return (d_idx, r_idx)
        return idx

    def _resolve_gate_active(self) -> bool:
        """Indica se o confidence-gating deve estar ativo neste momento."""
        if not self.dqn_confidence_gate_enable:
            return False
        return int(getattr(self, "training_episode_index", 0)) >= int(self.dqn_confidence_gate_min_episode)

    def _pair_from_action(self, action: int | Tuple[int, int]) -> Tuple[Any, Any, int]:
        """Resolve acao em (destroy, repair, pair_idx)."""
        idx = self._pair_index_from_action(action)
        destr, constr = self.pairs[idx]
        return destr, constr, idx

    def escolher_par_heuristicas(self):
        """Seleciona par de heuristicas via DQN ou roleta (com confidence-gating opcional)."""
        if self.use_dqn and self.pairs:
            state = self.extrair_estado()
            eps = 0.1 if self.modo_treino else 0.0
            action, info = self.dqn_trainer.select_action(state, epsilon=eps, return_info=True)

            gate_active = self._resolve_gate_active()
            low_conf = float(info.get("confidence", 0.0)) < float(self.dqn_confidence_gate_threshold)
            if gate_active and info.get("source") == "exploit" and low_conf:
                index_par = self._sample_pair_index_roulette()
            else:
                index_par = self._pair_index_from_action(action)

            destr, constr = self.pairs[index_par]
            self.uso_pairs[(destr.nome, constr.nome)] += 1
            return destr, constr, index_par

        index_par = self._sample_pair_index_roulette()
        destr, constr = self.pairs[index_par]
        self.uso_pairs[(destr.nome, constr.nome)] += 1
        return destr, constr, index_par

    def _should_use_rollout_inference(self) -> bool:
        """Decide se rollout DQN deve ser usado na inferência para esta instância."""
        if not bool(ALNS_ROLLOUT_ENABLE):
            return False
        n_clientes = int(self.problema_vrp.num_clientes)
        return n_clientes < int(ALNS_ROLLOUT_DISABLE_N_CLIENTS)

    def _large_instance_fast_mode_active(self) -> bool:
        """Indica se os atalhos conservadores para instancias grandes estao ativos."""
        return bool(LARGE_INSTANCE_FAST_MODE) and bool(LOCAL_SEARCH_ADAPTIVE_ENABLE)

    def is_large_instance_for_warm_start(self) -> bool:
        """Indica se a instancia aceita solucao inicial externa de grande porte."""
        return int(self.problema_vrp.num_clientes) >= int(LARGE_INSTANCE_WARM_START_MIN_N)

    def apply_initial_solution(
        self,
        solucao: List[Tuple[int, List[str]]],
        source: str = "external",
    ) -> None:
        """Substitui a solucao inicial do ALNS por uma solucao externa validada.

        A rotina repara cobertura, remove duplicatas, valida viabilidade e atualiza
        simultaneamente a solucao atual, a melhor solucao e a referencia de custo
        usada na normalizacao do estado.
        """
        repaired = self._restore_client_coverage(copy.deepcopy(solucao))
        custo = self.calculador_de_costos.calcular_custo_total(repaired)
        self.solucao_atual = copy.deepcopy(repaired)
        self.melhor_solucao = copy.deepcopy(repaired)
        self.melhor_custo = float(custo)
        self.custo_ref = max(1.0, float(custo))
        logger.info(
            "Solucao inicial externa aplicada (%s): custo=%.2f, rotas=%d",
            source,
            custo,
            len(repaired),
        )

    def _effective_use_3opt(self, requested: bool) -> bool:
        """Desativa 3-opt automaticamente quando a instancia passa do limiar grande."""
        if not requested:
            return False
        if self._large_instance_fast_mode_active():
            n_clientes = int(self.problema_vrp.num_clientes)
            if n_clientes >= int(LARGE_INSTANCE_DISABLE_3OPT_N):
                return False
        return True

    def _should_run_local_search(self, candidate_cost: float, current_cost: float) -> bool:
        """Decide se vale refinar um candidato por busca local nesta iteracao.

        Em instancias XL, candidatos muito piores que a solucao atual sao caros
        para refinar e raramente sao aceitos. O skip e limitado por uma chamada
        forcada periodica para manter diversidade e reduzir risco de perda de
        qualidade.
        """
        if not (
            self._large_instance_fast_mode_active()
            and bool(LARGE_INSTANCE_SKIP_LOCAL_SEARCH_ENABLE)
        ):
            return True

        n_clientes = int(self.problema_vrp.num_clientes)
        if n_clientes < int(LARGE_INSTANCE_SKIP_LOCAL_SEARCH_N):
            return True

        self._local_search_decision_counter += 1
        force_every = int(LARGE_INSTANCE_FORCE_LOCAL_SEARCH_EVERY)
        if force_every > 0 and self._local_search_decision_counter % force_every == 0:
            return True

        if candidate_cost <= current_cost:
            return True
        if candidate_cost < self.melhor_custo:
            return True

        worse_ratio = float(LARGE_INSTANCE_SKIP_LOCAL_SEARCH_WORSE_RATIO)
        return candidate_cost <= current_cost * (1.0 + max(0.0, worse_ratio))

    def _effective_local_search_limits(
        self,
        max_iter_two_opt: int,
        max_iter_three_opt: int,
    ) -> tuple[int, int, int, int]:
        """Calcula limites efetivos de busca local conforme porte da instância."""
        outer = max(1, int(LOCAL_SEARCH_MAX_GLOBAL_ITERS))
        two_it = max(1, int(max_iter_two_opt))
        three_it = max(1, int(max_iter_three_opt))
        three_route_cap = max(4, int(LOCAL_SEARCH_THREE_OPT_MAX_ROUTE_SIZE))

        if not bool(LOCAL_SEARCH_ADAPTIVE_ENABLE):
            return outer, two_it, three_it, three_route_cap

        n_clientes = int(self.problema_vrp.num_clientes)
        if n_clientes >= int(LOCAL_SEARCH_ADAPTIVE_N_XL):
            outer = min(outer, max(1, int(LOCAL_SEARCH_MAX_GLOBAL_ITERS_XL)))
            two_it = min(two_it, max(1, int(LOCAL_SEARCH_TWO_OPT_MAX_ITER_XL)))
            three_it = min(three_it, max(1, int(LOCAL_SEARCH_THREE_OPT_MAX_ITER_XL)))
            three_route_cap = min(
                three_route_cap,
                max(4, int(LOCAL_SEARCH_THREE_OPT_MAX_ROUTE_SIZE_XL)),
            )
        elif n_clientes >= int(LOCAL_SEARCH_ADAPTIVE_N_LARGE):
            outer = min(outer, max(1, int(LOCAL_SEARCH_MAX_GLOBAL_ITERS_LARGE)))
            two_it = min(two_it, max(1, int(LOCAL_SEARCH_TWO_OPT_MAX_ITER_LARGE)))
            three_it = min(three_it, max(1, int(LOCAL_SEARCH_THREE_OPT_MAX_ITER_LARGE)))
            three_route_cap = min(
                three_route_cap,
                max(4, int(LOCAL_SEARCH_THREE_OPT_MAX_ROUTE_SIZE_LARGE)),
            )

        return outer, two_it, three_it, three_route_cap



    def atualizar_peso_par(self, indice: int, melhorou: bool) -> None:
        """Atualiza rapidamente o peso de um par apos uma tentativa individual."""
        if melhorou:
            self.pair_weights[indice] *= 1.2
        else:
            self.pair_weights[indice] = max(1.0, self.pair_weights[indice] * 0.8)

    def aceita_solucao(self, novo_custo: float, custo_atual: float) -> bool:
        # sempre aceita se melhorou
        """Aplica a regra de aceitacao por melhoria direta ou Simulated Annealing."""
        if novo_custo < custo_atual:
            return True

        # no treino (sem SA): nÃ£o aceita piora
        if self.modo_treino and self.treino_sem_SA:
            return False

        # SA normal (log-space)
        delta = novo_custo - custo_atual
        T_min = 1e-6
        T = max(self.temperatura, T_min)
        z = -delta / T
        u = max(1e-12, random.random())
        return z >= math.log(u)

    def _same_clients(self, sol):
        """Implementa rotina interna de apoio ao fluxo principal."""
        todos = Counter(self.problema_vrp.id_para_indice_clientes.keys())
        presentes = Counter(c for _, r in sol for c in r)
        return presentes == todos

    def _missing_clients(self, sol):
        """Retorna clientes ausentes considerando multiplicidade."""
        todos = set(self.problema_vrp.id_para_indice_clientes.keys())
        presentes = {c for _, r in sol for c in r}
        return sorted(todos - presentes)

    def _deduplicate_solution(self, sol):
        """Remove ocorrencias repetidas mantendo a primeira visita de cada cliente."""
        vistos = set()
        dedup = []
        for dpt, rota in sol:
            nova = []
            for cid in rota:
                if cid in vistos:
                    continue
                vistos.add(cid)
                nova.append(cid)
            if nova:
                dedup.append((dpt, nova))
        return dedup

    def _restore_client_coverage(self, sol):
        """Garante cobertura exata dos clientes ou falha explicitamente."""
        repaired = self._deduplicate_solution(sol)
        faltantes = self._missing_clients(repaired)
        if faltantes:
            construtor = self.repair_ops[0] if self.repair_ops else None
            if construtor is not None:
                repaired = construtor.inserir(repaired, list(faltantes))
                repaired = self._deduplicate_solution(repaired)
                faltantes = self._missing_clients(repaired)

        for cid in list(faltantes):
            dpt = self.problema_vrp.selecionar_deposito_mais_proximo(cid)
            singleton = (dpt, [cid])
            if not self.problema_vrp.verificar_viabilidade_rota(singleton):
                raise RuntimeError(f"Cliente {cid} nao pode ser reinserido em rota unitaria viavel.")
            repaired.append(singleton)

        repaired = [rota for rota in repaired if rota[1]]
        if not self._same_clients(repaired):
            raise RuntimeError("Falha ao restaurar cobertura exata dos clientes.")
        if not all(self.problema_vrp.verificar_viabilidade_rota(rota) for rota in repaired):
            raise RuntimeError("Falha ao restaurar solucao com rotas viaveis.")
        return repaired

    def _softmax(self, xs: List[float], tau: Optional[float] = None) -> List[float]:
        """Converte pesos de pares em probabilidades estaveis para roleta."""
        if tau is None:
            tau = self.tau_select
        vals = [float(x) for x in xs]
        m = max(vals)
        denom_tau = max(1e-6, float(tau))
        exps = [math.exp((x - m) / denom_tau) for x in vals]
        s = sum(exps)
        if s <= 0 or not math.isfinite(s):
            n = len(vals)
            return [1.0 / n] * n
        return [e / s for e in exps]

    def atualiza_temperatura(self):
        """
        Atualiza a temperatura com fator de resfriamento e aplica piso numÃ©rico
        para evitar divisÃ£o por zero/overflow.
        """
        T_MIN = 1e-6
        self.temperatura = max(self.temperatura * self.fator_resfriamento, T_MIN)

    def reaquecer(self, fator: float = ALNS_REHEAT_FACTOR_DEFAULT):
        """
        Reaquece a temperatura (sem ultrapassar a inicial), Ãºtil apÃ³s reinicializaÃ§Ã£o parcial.
        """
        self.temperatura = min(self.temperatura * fator, TEMPERATURA_INICIAL)



    def reinicializar_parcial(self, solucao: List[Tuple[int, List[str]]]) -> List[Tuple[int, List[str]]]:
        """Remove uma fracao de clientes das rotas para escapar de estagnacao."""
        nova_solucao = []
        for rota in solucao:
            depot, clientes = rota
            if clientes:
                num_remover = int(len(clientes) * TAXA_REINICIALIZACAO)
                if num_remover > 0:
                    indices = random.sample(range(len(clientes)), num_remover)
                    nova_rota = [cliente for idx, cliente in enumerate(clientes) if idx not in indices]
                    nova_solucao.append((depot, nova_rota))
                else:
                    nova_solucao.append(rota)
            else:
                nova_solucao.append(rota)
        return nova_solucao


    def executar_passo(self, action: int | Tuple[int, int]) -> Tuple[np.ndarray, float, float, bool]:
        # custo antes do passo
        """Executa um passo de ambiente usado durante o treino do DQN.

        A acao escolhe um par destroy/repair, aplica reparo de cobertura, busca
        local, aceitacao SA e devolve ``(novo_estado, recompensa, custo, done)``.
        """
        custo_atual_prev = self.calculador_de_costos.calcular_custo_total(self.solucao_atual)

        # escolhe par e define Î³ do passo (fixo no treino, adaptativo fora)
        destr, constr, _ = self._pair_from_action(action)
        gamma_local = self.treino_fix_gamma if (self.modo_treino and self.treino_fix_gamma is not None) else self.gamma

        # destrÃ³i/reconstrÃ³i
        solucao_destruida, clientes_removidos = destr.destruir(self.solucao_atual, gamma_local)
        solucao_reconstruida = constr.inserir(solucao_destruida, clientes_removidos)
        solucao_nova = [rota for rota in solucao_reconstruida if rota[1]]

        solucao_nova = self._restore_client_coverage(solucao_nova)

        pre_ls_cost = self.calculador_de_costos.calcular_custo_total(solucao_nova)
        if self._should_run_local_search(pre_ls_cost, custo_atual_prev):
            solucao_nova = self.busca_local(solucao_nova, use_3opt=self.use_3opt)
            novo_custo = self.calculador_de_costos.calcular_custo_total(solucao_nova)
        else:
            novo_custo = pre_ls_cost

        # avalia custo e regra de aceitaÃ§Ã£o
        aceitou = self.aceita_solucao(novo_custo, custo_atual_prev)
        if aceitou:
            self.solucao_atual = solucao_nova
            custo_atual = novo_custo
        else:
            custo_atual = custo_atual_prev

        # melhora local / estagnaÃ§Ã£o por episÃ³dio (para done)
        melhorou_local = (novo_custo < custo_atual_prev)
        self.steps_sem_melhoria_ep = 0 if melhorou_local else (self.steps_sem_melhoria_ep + 1)

        # resfriar temperatura
        self.atualiza_temperatura()

        # recompensa base
        reward = calcular_recompensa(custo_atual_prev, novo_custo, self.melhor_custo)
        # bÃ´nus por bater best global
        if novo_custo + 1e-9 < self.melhor_custo:
            reward += 0.25
        # reforÃ§o se aceitou (metropolis)
        if aceitou:
            reward += 0.05
        # progressÃ£o clara ao best
        if (novo_custo + 1e-9) < (self.melhor_custo * 0.999):
            reward += 0.20
        reward = float(np.clip(reward, -0.6, 0.6))


        # critÃ©rio de tÃ©rmino do episÃ³dio (treino)
        done = (self.temperatura <= LIMIAR_TEMPERATURA) or (self.steps_sem_melhoria_ep >= self.limite_sem_melhoria_ep)

        # novo estado normalizado
        novo_estado = self.extrair_estado()
        return novo_estado, reward, novo_custo, done


    def two_opt(
        self,
        rota: Tuple[int, List[str]],
        max_iter: int = LOCAL_SEARCH_TWO_OPT_MAX_ITER,
    ) -> Tuple[int, List[str]]:
        """Melhora uma rota por inversoes 2-opt respeitando janelas e capacidade."""
        depot, clientes = rota
        if len(clientes) <= 2:
            return rota
        arrival_times = self.problema_vrp.calcular_arrival_times_completo((depot, clientes))
        if arrival_times is None:
            return rota
        best_route = clientes[:]
        best_times = arrival_times[:]
        best_cost = self.calculador_de_costos._calcular_distancia_rota((depot, best_route))
        improved = True
        iteration_count = 0
        while improved and iteration_count < max_iter:
            improved = False
            iteration_count += 1
            for i in range(len(best_route) - 1):
                for j in range(i+1, len(best_route)):
                    delta = self.calculador_de_costos.calcular_delta_two_opt((depot, best_route), i, j)
                    if delta < 0:
                        candidate_route = best_route[:]
                        candidate_times = best_times[:]
                        candidate_route[i:j+1] = list(reversed(candidate_route[i:j+1]))
                        if not self.problema_vrp._recalcular_arrival_times_parcial(depot, candidate_route, candidate_times, i):
                            continue
                        cand_cost = best_cost + delta
                        if cand_cost < best_cost:
                            best_route = candidate_route
                            best_times = candidate_times
                            best_cost = cand_cost
                            improved = True
                            break
                if improved:
                    break
        return (depot, best_route)

    def three_opt_incremental(
        self,
        rota: Tuple[int, List[str]],
        max_iter: int = LOCAL_SEARCH_THREE_OPT_MAX_ITER,
    ) -> Tuple[int, List[str]]:
        """Tenta recombinacoes 3-opt incrementais em rotas pequenas ou medias."""
        depot, clientes = rota
        n = len(clientes)
        if n < 4:
            return rota
        arrival_times = self.problema_vrp.calcular_arrival_times_completo((depot, clientes))
        if arrival_times is None:
            return rota
        best_route = clientes[:]
        best_times = arrival_times[:]
        best_cost = self.calculador_de_costos._calcular_distancia_rota((depot, best_route))
        improved = True
        iteration_count = 0
        while improved and iteration_count < max_iter:
            improved = False
            iteration_count += 1
            n = len(best_route)
            for i in range(n - 2):
                for j in range(i+1, n - 1):
                    for k in range(j+1, n):
                        A = best_route[:i+1]
                        B = best_route[i+1:j+1]
                        C = best_route[j+1:k+1]
                        D = best_route[k+1:]
                        candidatos = [
                            A + B[::-1] + C[::-1] + D,
                            A + B[::-1] + C + D,
                            A + B + C[::-1] + D,
                            A + C + B + D,
                            A + C[::-1] + B + D,
                            A + C + B[::-1] + D
                        ]
                        for new_perm in candidatos:
                            candidate_times = best_times[:]
                            if not self.problema_vrp._recalcular_arrival_times_parcial(depot, new_perm, candidate_times, i):
                                continue
                            new_cost = self.calculador_de_costos._calcular_distancia_rota((depot, new_perm))
                            if new_cost < best_cost:
                                best_route = new_perm
                                best_times = candidate_times
                                best_cost = new_cost
                                improved = True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
        return (depot, best_route)


    def _or_opt_intra(
        self,
        rota: Tuple[int, List[str]],
        max_chain: int = ALNS_OR_OPT_MAX_CHAIN,
    ) -> Tuple[int, List[str]]:
        """Move cadeias curtas dentro da mesma rota buscando reducao de custo."""
        depot, r = rota
        n = len(r)
        if n < 3:
            return rota
        best = r[:]
        best_cost = self.calculador_de_costos._calcular_distancia_rota((depot, best))
        improved = True
        while improved:
            improved = False
            for L in range(1, min(max_chain, n-1)+1):
                for i in range(n - L + 1):
                    seg = r[i:i+L]
                    rest = r[:i] + r[i+L:]
                    for j in range(len(rest)+1):
                        if j == i:
                            continue
                        cand = rest[:j] + seg + rest[j:]
                        if not self.problema_vrp.verificar_viabilidade_rota((depot, cand)):
                            continue
                        c = self.calculador_de_costos._calcular_distancia_rota((depot, cand))
                        if c + 1e-9 < best_cost:
                            best, best_cost = cand, c
                            r = cand
                            n = len(r)
                            improved = True
                            break
                    if improved: break
                if improved: break
        return (depot, best)


    def _relocate_inter(self, sol):
        """
        Move 1 cliente de uma rota para outra (best-improvement), respeitando
        janelas de tempo e capacidade. Retorna (nova_solucao, houve_mudanca).
        """
        best = None
        best_delta = 0.0
        route_costs = [
            self.calculador_de_costos._calcular_distancia_rota((depot, rota))
            for depot, rota in sol
        ]
        id_to_idx = self.problema_vrp.id_para_indice_clientes
        demandas = self.problema_vrp.demandas
        capacidade = self.problema_vrp.capacidade_veiculo
        route_demands = [
            sum(demandas[id_to_idx[c]] for c in rota)
            for _, rota in sol
        ]

        for i, (di, ri) in enumerate(sol):
            if not ri:
                continue
            cost_ri_before = route_costs[i]

            for a, cid in enumerate(ri):
                demanda_cid = demandas[id_to_idx[cid]]
                # remove cid da rota i
                ri_rem = ri[:a] + ri[a+1:]
                # (remover nunca piora capacidade; TW pode ficar igual/melhor â€” ainda assim validamos)
                if not self.problema_vrp.verificar_viabilidade_rota((di, ri_rem)):
                    continue
                cost_ri_after = self.calculador_de_costos._calcular_distancia_rota((di, ri_rem))

                for j, (dj, rj) in enumerate(sol):
                    if i == j:
                        continue
                    if route_demands[j] + demanda_cid > capacidade:
                        continue
                    cost_rj_before = route_costs[j]

                    # tenta todas as posiÃ§Ãµes de inserÃ§Ã£o em j
                    for b in range(len(rj) + 1):
                        rj_ins = rj[:b] + [cid] + rj[b:]
                        if not self.problema_vrp.verificar_viabilidade_rota((dj, rj_ins)):
                            continue

                        cost_rj_after = self.calculador_de_costos._calcular_distancia_rota((dj, rj_ins))

                        before = cost_ri_before + cost_rj_before
                        after  = cost_ri_after  + cost_rj_after
                        delta  = after - before

                        if delta < best_delta:
                            best_delta = delta
                            best = (i, a, j, b)

        if best is None:
            return sol, False

        i, a, j, b = best
        new_sol = copy.deepcopy(sol)
        cid = new_sol[i][1].pop(a)
        new_sol[j][1].insert(b, cid)
        return new_sol, True


    def _swap_inter(self, sol):
        """Troca 1 cliente de uma rota com 1 cliente de outra rota (best-improvement)."""
        best = None
        best_delta = 0.0
        route_costs = [
            self.calculador_de_costos._calcular_distancia_rota((depot, rota))
            for depot, rota in sol
        ]
        id_to_idx = self.problema_vrp.id_para_indice_clientes
        demandas = self.problema_vrp.demandas
        capacidade = self.problema_vrp.capacidade_veiculo
        route_demands = [
            sum(demandas[id_to_idx[c]] for c in rota)
            for _, rota in sol
        ]
        for i, (di, ri) in enumerate(sol):
            cost_ri_before = route_costs[i]
            for a, cA in enumerate(ri):
                demanda_a = demandas[id_to_idx[cA]]
                for j, (dj, rj) in enumerate(sol):
                    if i >= j:
                        continue
                    cost_rj_before = route_costs[j]
                    before = cost_ri_before + cost_rj_before
                    for b, cB in enumerate(rj):
                        demanda_b = demandas[id_to_idx[cB]]
                        carga_i_new = route_demands[i] - demanda_a + demanda_b
                        carga_j_new = route_demands[j] - demanda_b + demanda_a
                        if carga_i_new > capacidade or carga_j_new > capacidade:
                            continue
                        ri_new = ri[:a] + [cB] + ri[a+1:]
                        rj_new = rj[:b] + [cA] + rj[b+1:]

                        # checa viabilidade TW/capacidade nas rotas resultantes
                        if (self.problema_vrp.verificar_viabilidade_rota((di, ri_new)) and
                            self.problema_vrp.verificar_viabilidade_rota((dj, rj_new))):
                            after  = ( self.calculador_de_costos._calcular_distancia_rota((di, ri_new)) +
                                    self.calculador_de_costos._calcular_distancia_rota((dj, rj_new)) )
                            delta = after - before
                            if delta < best_delta:
                                best_delta = delta
                                best = (i, a, j, b)
        if best is None:
            return sol, False
        i, a, j, b = best
        sol = copy.deepcopy(sol)
        sol[i][1][a], sol[j][1][b] = sol[j][1][b], sol[i][1][a]
        return sol, True


    def _two_opt_star(self, sol):
        """Troca sufixos entre duas rotas quando o movimento reduz custo e e viavel."""
        best = None
        best_delta = 0.0
        route_costs = [
            self.calculador_de_costos._calcular_distancia_rota((depot, rota))
            for depot, rota in sol
        ]
        id_to_idx = self.problema_vrp.id_para_indice_clientes
        demandas = self.problema_vrp.demandas
        capacidade = self.problema_vrp.capacidade_veiculo
        route_demands = [
            sum(demandas[id_to_idx[c]] for c in rota)
            for _, rota in sol
        ]
        prefix_demands = []
        for _, rota in sol:
            p = [0]
            acc = 0
            for c in rota:
                acc += demandas[id_to_idx[c]]
                p.append(acc)
            prefix_demands.append(p)
        for i, (di, ri) in enumerate(sol):
            if len(ri) < 2: 
                continue
            cost_ri_before = route_costs[i]
            total_i = route_demands[i]
            pref_i = prefix_demands[i]
            for j, (dj, rj) in enumerate(sol):
                if i >= j or len(rj) < 2:
                    continue
                cost_rj_before = route_costs[j]
                before = cost_ri_before + cost_rj_before
                total_j = route_demands[j]
                pref_j = prefix_demands[j]
                for a in range(len(ri)-1):
                    left_i_demand = pref_i[a + 1]
                    right_i_demand = total_i - left_i_demand
                    for b in range(len(rj)-1):
                        left_j_demand = pref_j[b + 1]
                        right_j_demand = total_j - left_j_demand
                        cand_i_demand = left_i_demand + right_j_demand
                        cand_j_demand = left_j_demand + right_i_demand
                        if cand_i_demand > capacidade or cand_j_demand > capacidade:
                            continue
                        left_i, right_i = ri[:a+1], ri[a+1:]
                        left_j, right_j = rj[:b+1], rj[b+1:]
                        cand_i = left_i + right_j
                        cand_j = left_j + right_i
                        if (self.problema_vrp.verificar_viabilidade_rota((di, cand_i)) and
                            self.problema_vrp.verificar_viabilidade_rota((dj, cand_j))):
                            after  = ( self.calculador_de_costos._calcular_distancia_rota((di, cand_i)) +
                                    self.calculador_de_costos._calcular_distancia_rota((dj, cand_j)) )
                            delta = after - before
                            if delta < best_delta:
                                best_delta = delta
                                best = (i, j, cand_i, cand_j)
        if best is None:
            return sol, False
        i, j, cand_i, cand_j = best
        sol = copy.deepcopy(sol)
        sol[i] = (sol[i][0], cand_i)
        sol[j] = (sol[j][0], cand_j)
        return sol, True

    def busca_local(self,
                    solucao: List[Tuple[int, List[str]]],
                    use_3opt: bool = ALNS_BUSCA_LOCAL_USE_3OPT_DEFAULT,
                    max_iter_two_opt: int = LOCAL_SEARCH_TWO_OPT_MAX_ITER,
                    max_iter_three_opt: int = LOCAL_SEARCH_THREE_OPT_MAX_ITER) -> List[Tuple[int, List[str]]]:

        """Aplica a busca local composta sobre uma solucao completa.

        A rotina alterna movimentos intra-rota (relocate, swap, Or-Opt, 2-opt/3-opt)
        e movimentos inter-rotas (relocate, swap e 2-opt*) ate nao haver melhoria
        ou ate atingir os limites adaptativos por porte da instancia.
        """
        current = copy.deepcopy(solucao)
        current_cost = self.calculador_de_costos.calcular_custo_total(current)
        max_outer_iter, eff_two_opt_iter, eff_three_opt_iter, eff_three_opt_route_cap = (
            self._effective_local_search_limits(
                max_iter_two_opt=max_iter_two_opt,
                max_iter_three_opt=max_iter_three_opt,
            )
        )
        use_3opt = self._effective_use_3opt(use_3opt)

        improved = True
        outer_iter = 0
        while improved and outer_iter < max_outer_iter:
            improved = False
            outer_iter += 1

            # â€”â€”â€” (-1) Intra-rota: relocate e swap (rÃ¡pidos) â€”â€”â€”
            # aplicam diretamente em 'current'
            for i, rota in enumerate(current):
                rr = self._relocate_intra(rota)
                if rr[1] != rota[1]:
                    current[i] = rr
                    improved = True

            for i, rota in enumerate(current):
                ss = self._swap_intra(rota)
                if ss[1] != current[i][1]:
                    current[i] = ss
                    improved = True

            # se houve alguma melhora nas passadas rÃ¡pidas, atualiza custo
            if improved:
                current_cost = self.calculador_de_costos.calcular_custo_total(current)

            # â€”â€”â€” AGORA criamos new_sol, como cÃ³pia do estado *atualizado* â€”â€”â€”
            new_sol = copy.deepcopy(current)

            # â€”â€”â€” (0) Intra-rota: Or-Opt â€”â€”â€”
            for i, rota in enumerate(current):
                rota_or = self._or_opt_intra(rota, max_chain=ALNS_OR_OPT_MAX_CHAIN)
                if rota_or[1] != rota[1]:
                    new_sol[i] = rota_or
                    improved = True

            # â€”â€”â€” (1) Intra-rota: 2-opt ou 3-opt â€”â€”â€”
            for i, rota in enumerate(new_sol):
                _, clientes_rota = rota
                use_three_opt_now = (
                    use_3opt and len(clientes_rota) <= int(eff_three_opt_route_cap)
                )
                melhor = (
                    self.three_opt_incremental(rota, eff_three_opt_iter)
                    if use_three_opt_now
                    else self.two_opt(rota, eff_two_opt_iter)
                )
                if melhor[1] != new_sol[i][1]:
                    new_sol[i] = melhor
                    improved = True

            if improved:
                current = new_sol
                current_cost = self.calculador_de_costos.calcular_custo_total(current)
                # volta ao topo para tentar outro ciclo de melhorias intra
                continue

            # â€”â€”â€” (2) Entre-rotas: duas passadas relocate/swap/2opt* â€”â€”â€”
            for _ in range(2):  # duas varreduras leves capturam cadeias curtas
                moved = False
                for move in (self._relocate_inter, self._swap_inter, self._two_opt_star):
                    cand, ok = move(current)
                    if not ok:
                        continue
                    # seguranÃ§a: garante o mesmo conjunto de clientes
                    if not self._same_clients(cand):
                        continue
                    cand_cost = self.calculador_de_costos.calcular_custo_total(cand)
                    if cand_cost + 1e-9 < current_cost:
                        current = cand
                        current_cost = cand_cost
                        improved = True
                        moved = True
                        break
                if not moved:
                    break

        return current




    def atualizar_gamma(self, houve_melhoria: bool) -> None:
        """Ajusta a intensidade de remocao conforme melhoria ou estagnacao."""
        if houve_melhoria:
            self.gamma = max(
                self.gamma_min,
                int(self.gamma * ALNS_GAMMA_DECAY_ON_IMPROVEMENT),
            )
        else:
            self.gamma = min(
                self.gamma_max,
                int(self.gamma * ALNS_GAMMA_GROWTH_ON_NO_IMPROVEMENT),
            )
        logger.debug("Î³ atualizado para: %d", self.gamma)

    def executar(self) -> List[Tuple[int, List[str]]]:
        """Roda o ciclo ALNS completo e retorna a melhor solucao encontrada."""
        start_exec = time.time()
        custo_atual = self.calculador_de_costos.calcular_custo_total(self.solucao_atual)
        self._reset_run_logs()


        # melhor comeÃ§a valendo a inicial
        self.melhor_custo   = custo_atual
        self.melhor_solucao = self.solucao_atual

        for it in range(self.num_iteracoes):
            # â€”â€”â€” 1) Usa gamma adaptativo corrente da classe â€”â€”â€”
            gamma_usado = int(max(self.gamma_min, min(self.gamma_max, self.gamma)))
            logger.debug("Iter %3d | Î³_adapt = %3d", it + 1, gamma_usado)

            # â€”â€”â€” 2) DestrÃ³i e reconstrÃ³i usando gamma adaptativo â€”â€”â€”
            # destr, constr, idx_par = self.escolher_par_heuristicas()
            if self.use_dqn and not self.modo_treino:
                if self._should_use_rollout_inference():
                    action = self._choose_action_with_rollout(k=ALNS_ROLLOUT_TOP_K)
                    destr, constr, idx_par = self._pair_from_action(action)
                    self.uso_pairs[(destr.nome, constr.nome)] += 1
                else:
                    destr, constr, idx_par = self.escolher_par_heuristicas()
            else:
                destr, constr, idx_par = self.escolher_par_heuristicas()
            self.seg_used[idx_par] += 1  # marcou uso no segmento

            sol_d, rem = destr.destruir(self.solucao_atual, gamma_usado)
            sol_r      = constr.inserir(sol_d, rem)
            sol_n      = [r for r in sol_r if r[1]]


            sol_n = self._restore_client_coverage(sol_n)

            # â€”â€”â€” 3) Avalia custo e aceita ou rejeita â€”â€”â€”
            custo_atual_prev = custo_atual
            pre_ls_cost = self.calculador_de_costos.calcular_custo_total(sol_n)
            if self._should_run_local_search(pre_ls_cost, custo_atual_prev):
                sol_n = self.busca_local(sol_n, use_3opt=self.use_3opt)
                novo_custo = self.calculador_de_costos.calcular_custo_total(sol_n)
            else:
                novo_custo = pre_ls_cost
            aceitou    = self.aceita_solucao(novo_custo, custo_atual_prev)

            if aceitou:
                self.solucao_atual = sol_n
                custo_atual        = novo_custo
            melhorou_local = (novo_custo < custo_atual_prev)

            # â€”â€”â€” 3.1) Eventos do segmento para o par escolhido â€”â€”â€”
            if novo_custo < self.melhor_custo:
                self.seg_best[idx_par] += 1
            elif aceitou and melhorou_local:
                self.seg_better[idx_par] += 1
            elif aceitou:
                self.seg_worse[idx_par] += 1

            # â€”â€”â€” 4) Melhor global â€”â€”â€”
            if novo_custo < self.melhor_custo:
                self.melhor_custo   = novo_custo
                self.melhor_solucao = sol_n
                self.iteracoes_sem_melhoria = 0
                logger.info("âž¡ï¸ Nova MELHOR soluÃ§Ã£o na iter %3d: custo = %.2f", it+1, novo_custo)
            else:
                self.iteracoes_sem_melhoria += 1

            # â€”â€”â€” 5) Fechamento de segmento Ï† + decay por nÃ£o-uso â€”â€”â€”
            self.segment_counter += 1  
            if self.segment_counter >= self.phi:
                w1, w2, w3 = self.omega
                for j in range(len(self.pairs)):
                    score = w1 * self.seg_best[j] + w2 * self.seg_better[j] + w3 * self.seg_worse[j]
                    w_new = self.rho * self.pair_weights[j] + (1 - self.rho) * max(1.0, score)
                    if self.seg_used[j] == 0:  # decay por nÃ£o-uso
                        w_new = (1 - self.nonuse_beta) * w_new + self.nonuse_beta * 1.0
                    self.pair_weights[j] = w_new

                total = sum(self.pair_weights)
                if total > 0:
                    self.pair_weights = [w * len(self.pairs) / total for w in self.pair_weights]

                # reset do segmento
                self.segment_counter = 0
                self.seg_best   = [0] * len(self.pairs)
                self.seg_better = [0] * len(self.pairs)
                self.seg_worse  = [0] * len(self.pairs)
                self.seg_used   = [0] * len(self.pairs)

            # â€”â€”â€” 6) Temperatura + Î³ adaptativo â€”â€”â€”
            self.atualiza_temperatura()
            if self.parada_temperatura_ativa and self.temperatura <= LIMIAR_TEMPERATURA:
                logger.info("Parada antecipada: temperatura â‰¤ limiar (%.6f).", LIMIAR_TEMPERATURA)
                break
            self.atualizar_gamma(melhorou_local)
            
            accepted = 1 if aceitou else 0
            accepted_worse  = 1 if (aceitou and (not melhorou_local) and (novo_custo > custo_atual_prev + 1e-12)) else 0
            accepted_better = 1 if (aceitou and  melhorou_local) else 0

            if accepted_better:
                self.accept_counts["better"] += 1
            elif accepted_worse:
                self.accept_counts["worse"] += 1
            else:
                self.accept_counts["rejected"] += 1

            destr_nome  = destr.nome  if hasattr(destr, "nome")  else str(destr)
            constr_nome = constr.nome if hasattr(constr, "nome") else str(constr)
            self.iter_history.append({
                "it": it + 1,
                "pair_destr": destr_nome,
                "pair_constr": constr_nome,
                "gamma_used": int(gamma_usado),
                "cost_prev": float(custo_atual_prev),
                "new_cost": float(novo_custo),
                "accepted": int(accepted),
                "accepted_worse": int(accepted_worse),
                "best_cost_so_far": float(self.melhor_custo),
                "temperature": float(self.temperatura),  # jÃ¡ atualizada
                "elapsed_sec": float(time.time() - self.exec_start_time),
            })

            # â€”â€”â€” 7) ReinicializaÃ§Ã£o parcial â€”â€”â€”
            if self.iteracoes_sem_melhoria >= self.limite_sem_melhoria:
                self.solucao_atual = self.reinicializar_parcial(self.solucao_atual)
                self.solucao_atual = self._restore_client_coverage(self.solucao_atual)
                custo_atual = self.calculador_de_costos.calcular_custo_total(self.solucao_atual)
                self.reaquecer(fator=ALNS_REHEAT_FACTOR_RESTART)
                logger.debug("Temperatura reativada para: %.4f", self.temperatura)
                self.iteracoes_sem_melhoria = 0

            # â€”â€”â€” 8) Logs periÃ³dicos â€”â€”â€”
            if (it+1) % 50 == 0:
                destr_nome = destr.nome if hasattr(destr, "nome") else str(destr)
                constr_nome = constr.nome if hasattr(constr, "nome") else str(constr)
                logger.info(
                    "Iter %3d | Par:(%s,%s) | atual=%.2f | best=%.2f | T=%.4f | Î³_adapt=%3d",
                    it+1, destr_nome, constr_nome,
                    custo_atual, self.melhor_custo,
                    self.temperatura, self.gamma
                )

        # â€”â€”â€” Fechamento parcial (se terminou no meio do segmento) â€”â€”â€”
        if self.segment_counter > 0:
            w1, w2, w3 = self.omega
            for j in range(len(self.pairs)):
                score = w1 * self.seg_best[j] + w2 * self.seg_better[j] + w3 * self.seg_worse[j]
                w_new = self.rho * self.pair_weights[j] + (1 - self.rho) * max(1.0, score)
                if self.seg_used[j] == 0:  # aplicar tambÃ©m o decay por nÃ£o-uso
                    w_new = (1 - self.nonuse_beta) * w_new + self.nonuse_beta * 1.0
                self.pair_weights[j] = w_new

            total = sum(self.pair_weights)
            if total > 0:
                self.pair_weights = [w * len(self.pairs) / total for w in self.pair_weights]

            # reset (opcional)
            self.segment_counter = 0
            self.seg_best   = [0] * len(self.pairs)
            self.seg_better = [0] * len(self.pairs)
            self.seg_worse  = [0] * len(self.pairs)
            self.seg_used   = [0] * len(self.pairs)

        logger.info("EXECUÃ‡ÃƒO FINALIZADA | best=%.2f em %ds",
                    self.melhor_custo, time.time()-start_exec)
        

        return self.melhor_solucao
    
    def treinar_agente(
        self,
        num_episodios: int,
        max_steps_per_episode: int = ALNS_TREINO_MAX_STEPS_MAIN,
    ):
        """Treina o agente DQN usando a propria instancia ALNS como ambiente."""
        if self.use_dqn:
            print("Treinando agente DQN...")
            self.dqn_trainer.treinar_com_ambiente(self, num_episodios, max_steps_per_episode=max_steps_per_episode)
        else:
            print("Modo DQN desabilitado.")

    def testar_agente(self, num_episodios_teste: int):
        """Executa rotina de teste e retorna métricas agregadas."""
        if self.use_dqn:
            print("Testando agente DQN...")
            return self.dqn_tester.testar(num_episodios_teste)
        else:
            print("Modo DQN desabilitado. NÃ£o hÃ¡ teste do agente.")

    def set_modo_treino(
        self,
        ativo: bool,
        fix_gamma: Optional[int] = None,
        sem_SA: bool = ALNS_SET_MODO_TREINO_SEM_SA_DEFAULT,
    ):
        """Atualiza configuração interna para controlar o comportamento da execução."""
        self.modo_treino = ativo
        self.treino_fix_gamma = fix_gamma
        self.treino_sem_SA = sem_SA

    def reset_ep(self):
        """Reinicia o ambiente de treino a partir de uma solucao sweep reparada."""
        self.steps_sem_melhoria_ep = 0
        self.temperatura = TEMPERATURA_INICIAL

        # recomeÃ§a com sweep + reparo (ou uma leve perturbaÃ§Ã£o)
        base = gerar_solucao_sweep(self.problema_vrp)
        construtor = None
        # usa o primeiro construtor configurado (igual ao __init__)
        if self.pairs:
            _, construtor = self.pairs[0]
        if construtor is None or not isinstance(construtor, HeuristicasConstrutivas):
            construtor = HeuristicasConstrutivas(
                self.problema_vrp,
                self.calculador_de_costos,
                ApoioALNS(self.problema_vrp, self.calculador_de_costos, {"gamma_base": DEFAULT_GAMMA_BASE}),
                "InserÃ§Ã£o Gulosa",
            )
        self.solucao_atual = reparar_solucao_inicial(self.problema_vrp, construtor, base)
        self.melhor_solucao = copy.deepcopy(self.solucao_atual)
        self.melhor_custo   = self.calculador_de_costos.calcular_custo_total(self.solucao_atual)
        self.custo_ref      = max(1.0, self.melhor_custo)



    def _reset_run_logs(self):
        """Limpa historico de iteracoes e contadores antes de uma execucao."""
        self.iter_history.clear()
        self.accept_counts = {"better": 0, "worse": 0, "rejected": 0}
        self.exec_start_time = time.time()
        self._local_search_decision_counter = 0

    def save_iteration_history_csv(self, path_csv: str):
        """Salva o historico por iteracao em CSV para analise posterior."""
        Path(path_csv).parent.mkdir(parents=True, exist_ok=True)
        if not self.iter_history:
            return
        fields = list(self.iter_history[0].keys())
        with open(path_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(self.iter_history)

    def build_run_summary(self, instance_name: str, total_time: float) -> dict:
        """Monta um resumo JSON-serializavel da execucao atual."""
        total = sum(self.accept_counts.values()) or 1
        pair_names = [ (d.nome, c.nome) for (d, c) in self.pairs ]
        pair_weights = { f"{d}/{c}": float(self.pair_weights[i]) for i,(d,c) in enumerate(self.pairs) }
        return {
            "instance": instance_name,
            "best_cost": float(self.melhor_custo),
            "iterations": len(self.iter_history),
            "time_sec": float(total_time),
            "accept_rate_better": self.accept_counts["better"] / total,
            "accept_rate_worse":  self.accept_counts["worse"]  / total,
            "reject_rate":        self.accept_counts["rejected"] / total,
            "final_temperature": float(self.temperatura),
            "gamma_final": int(self.gamma),
            "pair_weights": pair_weights,
            "pair_usage": { f"{d}/{c}": int(self.uso_pairs[(d.nome, c.nome)]) for (d,c) in self.pairs },
        }

    def save_run_summary_json(self, path_json: str, summary: dict):
        """Persiste o resumo agregado de execucao em formato JSON."""
        Path(path_json).parent.mkdir(parents=True, exist_ok=True)
        with open(path_json, "w") as f:
            json.dump(summary, f, indent=2)

    # dentro da classe ALNS
    def _choose_action_with_rollout(self, k: int = ALNS_ROLLOUT_TOP_K) -> int | Tuple[int, int]:
        """
        Test-time rollout de profundidade 2:
        1) pega top-k aÃ§Ãµes via Q.
        2) para cada aÃ§Ã£o, simula 1 passo -> custo1.
        3) para cada uma dessas k, pega top-2 prÃ³ximas aÃ§Ãµes e simula mais 1 passo (greedy pelo Q) -> custo2.
        Retorna a aÃ§Ã£o (do primeiro passo) com menor custo2.
        """
        import copy

        device = self.dqn_trainer.device
        state0 = np.nan_to_num(self.extrair_estado(), nan=0.0, posinf=1e6, neginf=-1e6)

        # Confidence-gating: baixa confianca -> fallback direto para roulette.
        gate_active = self._resolve_gate_active()
        gate_action, gate_info = self.dqn_trainer.select_action(state0, epsilon=0.0, return_info=True)
        low_conf = float(gate_info.get("confidence", 0.0)) < float(self.dqn_confidence_gate_threshold)
        if gate_active and gate_info.get("source") == "exploit" and low_conf:
            idx_fallback = self._sample_pair_index_roulette()
            return self._action_from_pair_index(idx_fallback)

        def _top_actions_from_state(state_vec: np.ndarray, top_k: int) -> list[int | Tuple[int, int]]:
            """Extrai as melhores acoes DQN para um estado durante o rollout."""
            with torch.no_grad():
                out = self.dqn_trainer.q_network(
                    torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
                )
            if self.dqn_policy_mode == "two_head":
                qd, qr = out
                qd = qd[0]
                qr = qr[0]
                kd = min(int(top_k), int(qd.numel()))
                kr = min(int(top_k), int(qr.numel()))
                d_idx = torch.topk(qd, k=kd).indices.tolist()
                r_idx = torch.topk(qr, k=kr).indices.tolist()
                scored: list[Tuple[float, Tuple[int, int]]] = []
                for d in d_idx:
                    for r in r_idx:
                        score = float(qd[d].item() + qr[r].item())
                        scored.append((score, (int(d), int(r))))
                scored.sort(key=lambda x: x[0], reverse=True)
                return [a for _, a in scored[: max(1, int(top_k))]]

            q = out[0]
            kk = min(int(top_k), int(q.numel()))
            topk = torch.topk(q, k=kk)
            return [int(v) for v in topk.indices.tolist()]

        cand1 = _top_actions_from_state(state0, max(1, int(k)))
        if not cand1:
            return gate_action

        base_sol   = copy.deepcopy(self.solucao_atual)
        base_T     = self.temperatura
        base_gamma = self.gamma
        base_steps_sem_melhoria = self.steps_sem_melhoria_ep
        base_ls_counter = self._local_search_decision_counter

        best: Tuple[float, int | Tuple[int, int]] = (float("inf"), cand1[0])

        for a1 in cand1:
            # simula primeiro passo
            self.solucao_atual = copy.deepcopy(base_sol)
            self.temperatura   = base_T
            self.gamma         = base_gamma
            self.steps_sem_melhoria_ep = base_steps_sem_melhoria
            self._local_search_decision_counter = base_ls_counter
            s1, _, c1, _ = self.executar_passo(a1)
            sol_after_a1 = copy.deepcopy(self.solucao_atual)
            temp_after_a1 = self.temperatura
            gamma_after_a1 = self.gamma
            steps_after_a1 = self.steps_sem_melhoria_ep

            # top-2 para o segundo passo
            s1 = np.nan_to_num(s1, nan=0.0, posinf=1e6, neginf=-1e6)
            cand2 = _top_actions_from_state(s1, top_k=2)

            best_c2 = c1
            for a2 in cand2:
                self.solucao_atual = copy.deepcopy(sol_after_a1)
                self.temperatura = temp_after_a1
                self.gamma = gamma_after_a1
                self.steps_sem_melhoria_ep = steps_after_a1
                self._local_search_decision_counter = base_ls_counter
                s2, _, c2, _ = self.executar_passo(a2)
                if c2 < best_c2:
                    best_c2 = c2

            if best_c2 < best[0]:
                best = (best_c2, a1)

        # restaura
        self.solucao_atual = base_sol
        self.temperatura   = base_T
        self.gamma         = base_gamma
        self.steps_sem_melhoria_ep = base_steps_sem_melhoria
        self._local_search_decision_counter = base_ls_counter
        return best[1]

    def _relocate_intra(self, rota: Tuple[int, List[str]]):
        """Move um cliente dentro da mesma rota quando ha ganho de distancia."""
        depot, r = rota
        n = len(r)
        if n < 3:
            return rota
        best = r[:]
        best_cost = self.calculador_de_costos._calcular_distancia_rota((depot, best))
        improved = True
        while improved:
            improved = False
            for i in range(n):
                for j in range(n + 1):
                    if j == i or j == i + 1:
                        continue
                    cand = best[:i] + best[i+1:]
                    cand = cand[:j if j < i else j-1] + [best[i]] + cand[j if j < i else j-1:]
                    if not self.problema_vrp.verificar_viabilidade_rota((depot, cand)):
                        continue
                    c = self.calculador_de_costos._calcular_distancia_rota((depot, cand))
                    if c + 1e-9 < best_cost:
                        best_cost = c
                        best = cand
                        improved = True
                        n = len(best)
                        break
                if improved: break
        return (depot, best)

    def _swap_intra(self, rota: Tuple[int, List[str]]):
        """Troca dois clientes da mesma rota preservando viabilidade."""
        depot, r = rota
        n = len(r)
        if n < 2:
            return rota
        best = r[:]
        best_cost = self.calculador_de_costos._calcular_distancia_rota((depot, best))
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 1, n):
                    cand = best[:]
                    cand[i], cand[j] = cand[j], cand[i]
                    if not self.problema_vrp.verificar_viabilidade_rota((depot, cand)):
                        continue
                    c = self.calculador_de_costos._calcular_distancia_rota((depot, cand))
                    if c + 1e-9 < best_cost:
                        best_cost = c
                        best = cand
                        improved = True
                        break
                if improved: break
        return (depot, best)

# ---------------------------
# Classes para DQN
# ---------------------------

def main_alns(
    use_3opt: bool = ALNS_DEFAULT_USE_3OPT,
    use_dqn: bool = ALNS_DEFAULT_USE_DQN,
    filename: Optional[str] = None,
    dqn_model_path: Optional[str] = None,
    dqn_policy_mode: Optional[str] = None,
    train_dqn_before_run: bool = True,
    initial_solution_path: Optional[str] = None,
    reference_solution_path: Optional[str] = None,
) -> Tuple[List[Tuple[int, List[str]]], Optional[VRP_instance], Optional["ALNS"]]:
    """Executa o fluxo ponta a ponta para uma instancia VRP.

    Cria a instancia, monta custos e heuristicas, carrega ou treina o DQN quando
    solicitado, roda o ALNS e grava resultado textual, historico CSV e resumo JSON.
    Excecoes sao registradas e propagadas para que CLI/batches falhem de forma
    explicita.
    """
    try:
        problema_vrp = main_instance(
            num_clientes=DEFAULT_NUM_CLIENTES,
            num_depositos=DEFAULT_NUM_DEPOSITOS,
            capacidade_veiculo=DEFAULT_CAPACIDADE_VEICULO,
            tempo_maximo_rota=DEFAULT_TEMPO_MAXIMO_ROTA,
            arquivo_instancia=filename,
        )

        calculador = CalculadorDeCustos(problema_vrp)
        apoio_alns = ApoioALNS(problema_vrp, calculador, {"gamma_base": DEFAULT_GAMMA_BASE})
        heuristicas_destrutivas, heuristicas_construtivas = build_heuristics(
            problema_vrp,
            calculador,
            apoio_alns,
        )

        alns_instance = ALNS(
            problema_vrp,
            calculador,
            heuristicas_destrutivas,
            heuristicas_construtivas,
            num_iteracoes=ALNS_NUM_ITERACOES_MAIN,
            use_3opt=use_3opt,
            use_dqn=use_dqn,
            state_dim=ALNS_STATE_DIM_DQN if use_dqn else ALNS_STATE_DIM_MAIN,
            action_dim=len(heuristicas_destrutivas) * len(heuristicas_construtivas),
            dqn_policy_mode=dqn_policy_mode,
        )

        initial_solution_eval: dict[str, Any] | None = None
        reference_solution_eval: dict[str, Any] | None = None
        large_for_reference = alns_instance.is_large_instance_for_warm_start()

        if initial_solution_path:
            if not large_for_reference:
                logger.warning(
                    "Solucao inicial externa ignorada: instancia com %d clientes < limiar de grande porte %d.",
                    problema_vrp.num_clientes,
                    LARGE_INSTANCE_WARM_START_MIN_N,
                )
            else:
                solucao_inicial_ext, reported_cost = ler_solucao_sol(
                    initial_solution_path,
                    problema_vrp,
                )
                initial_solution_eval = avaliar_solucao_referencia(
                    solucao_inicial_ext,
                    problema_vrp,
                    calculador,
                )
                initial_solution_eval.update(
                    {
                        "path": str(initial_solution_path),
                        "reported_cost": None if reported_cost is None else float(reported_cost),
                    }
                )
                alns_instance.apply_initial_solution(
                    solucao_inicial_ext,
                    source=str(initial_solution_path),
                )
                if reference_solution_path is None:
                    reference_solution_path = initial_solution_path

        if reference_solution_path and large_for_reference:
            if reference_solution_path == initial_solution_path and initial_solution_eval is not None:
                reference_solution_eval = dict(initial_solution_eval)
            else:
                solucao_ref, reported_cost = ler_solucao_sol(
                    reference_solution_path,
                    problema_vrp,
                )
                reference_solution_eval = avaliar_solucao_referencia(
                    solucao_ref,
                    problema_vrp,
                    calculador,
                )
                reference_solution_eval.update(
                    {
                        "path": str(reference_solution_path),
                        "reported_cost": None if reported_cost is None else float(reported_cost),
                    }
                )
        elif reference_solution_path and not large_for_reference:
            logger.warning(
                "Solucao de referencia ignorada: instancia com %d clientes < limiar de grande porte %d.",
                problema_vrp.num_clientes,
                LARGE_INSTANCE_WARM_START_MIN_N,
            )

        if use_dqn:
            if dqn_model_path:
                caminho_modelo = Path(dqn_model_path)
                if not caminho_modelo.exists():
                    raise FileNotFoundError(
                        f"Modelo DQN nao encontrado em: {caminho_modelo}"
                    )
                alns_instance.dqn_trainer.carregar_modelo(str(caminho_modelo))
                alns_instance.set_modo_treino(False, fix_gamma=None, sem_SA=False)
                alns_instance.dqn_trainer.q_network.eval()
                logger.info("Modelo DQN carregado de: %s", caminho_modelo)
            elif train_dqn_before_run:
                alns_instance.treinar_agente(
                    num_episodios=ALNS_TREINO_EPISODIOS_MAIN,
                    max_steps_per_episode=ALNS_TREINO_MAX_STEPS_MAIN,
                )
                alns_instance.testar_agente(
                    num_episodios_teste=ALNS_TESTE_EPISODIOS_MAIN
                )

        start = time.time()
        melhor_solucao = alns_instance.executar()
        total_time = time.time() - start

        custo_solucao = calculador.calcular_custo_total(melhor_solucao)
        logger.info("Custo da Melhor Solucao: %.2f", custo_solucao)

        melhor_solucao_filtrada = [rota for rota in melhor_solucao if rota[1]]
        for i, rota in enumerate(melhor_solucao_filtrada, 1):
            logger.info("Rota %d: %s", i, rota)

        results_instances_dir = SINGLE_RUN_RESULT_PATH.parent
        results_instances_dir.mkdir(parents=True, exist_ok=True)
        if filename:
            nome_base_instancia = Path(str(filename)).stem
            result_path = results_instances_dir / f"{nome_base_instancia}_resultado.txt"
        else:
            nome_base_instancia = "single_run"
            result_path = SINGLE_RUN_RESULT_PATH
        history_path = results_instances_dir / f"{nome_base_instancia}_iter_history.csv"
        summary_path = results_instances_dir / f"{nome_base_instancia}_summary.json"

        salvar_resultados(
            nome_arquivo=str(result_path),
            custo_objetivo=custo_solucao,
            rotas=melhor_solucao_filtrada,
            tempo_execucao=total_time,
            pairs=alns_instance.pairs,
            uso_pairs=alns_instance.uso_pairs,
            pair_weights=alns_instance.pair_weights,
            calculador=calculador,
        )
        alns_instance.save_iteration_history_csv(str(history_path))
        summary = alns_instance.build_run_summary(
            instance_name=nome_base_instancia,
            total_time=total_time,
        )
        if reference_solution_eval:
            ref_baseline = float(
                reference_solution_eval.get("reported_cost")
                or reference_solution_eval["cost"]
            )
            summary["reference_solution"] = reference_solution_eval
            summary["gap_to_reference_pct"] = float(
                100.0 * (summary["best_cost"] - ref_baseline) / max(ref_baseline, 1e-9)
            )
            summary["improved_reference"] = bool(summary["best_cost"] + 1e-9 < ref_baseline)

        if initial_solution_eval:
            init_baseline = float(
                initial_solution_eval.get("reported_cost")
                or initial_solution_eval["cost"]
            )
            summary["initial_solution"] = initial_solution_eval
            summary["improvement_from_initial_pct"] = float(
                100.0 * (init_baseline - summary["best_cost"]) / max(init_baseline, 1e-9)
            )
        alns_instance.save_run_summary_json(str(summary_path), summary)

        return melhor_solucao_filtrada, problema_vrp, alns_instance

    except Exception as e:
        logger.exception("Erro durante a execucao do ALNS: %s", e)
        raise


def salvar_agente_dqn(alns_instance: ALNS, caminho: str) -> None:
    """Salva o estado do agente DQN associado a uma instancia ALNS."""
    alns_instance.dqn_trainer.salvar_modelo(caminho)
    print(f"Modelo DQN salvo em: {caminho}")


def carregar_agente_dqn(alns_instance: ALNS, caminho: str) -> None:
    """Carrega pesos DQN previamente salvos para uma instancia ALNS."""
    alns_instance.dqn_trainer.carregar_modelo(caminho)
    print(f"Modelo DQN carregado de: {caminho}")


__all__ = [
    "ApoioALNS",
    "ALNS",
    "calcular_recompensa",
    "main_alns",
    "salvar_agente_dqn",
    "carregar_agente_dqn",
]
