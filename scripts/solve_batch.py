"""Execução em lote para resolver múltiplas instâncias com modelo DQN treinado.

Percorre arquivos de instância, executa restarts por instância, salva resultados por
execução e consolida estatísticas globais."""

import csv
import json
import random
import time
from copy import deepcopy
from glob import glob
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alns_dqn.alns.engine import ALNS, ApoioALNS
from alns_dqn.alns.initial_solution import reparar_solucao_inicial
from alns_dqn.config import (
    ALNS_NUM_ITERACOES_BATCH,
    ALNS_STATE_DIM_DQN,
    BATCH_RESTARTS,
    BATCH_SEED_BASE,
    BATCH_USE_3OPT,
    BATCH_USE_DQN,
    DEFAULT_CAPACIDADE_VEICULO,
    DEFAULT_GAMMA_BASE,
    DEFAULT_NUM_CLIENTES,
    DEFAULT_NUM_DEPOSITOS,
    DEFAULT_SOLOMON_GLOB,
    DEFAULT_TEMPO_MAXIMO_ROTA,
    RESULTS_INSTANCES_DIR,
    TRAIN_MODEL_PATH,
)
from alns_dqn.core.costs import CalculadorDeCustos
from alns_dqn.factory.heuristics_factory import build_heuristics
from alns_dqn.io.instance_factory import main_instance
from alns_dqn.io.results import salvar_resultados


def solve_one_instance(
    model_path: str,
    instancia_path: str,
    out_dir: str,
    num_iteracoes: int = ALNS_NUM_ITERACOES_BATCH,
    use_3opt: bool = BATCH_USE_3OPT,
    use_dqn: bool = BATCH_USE_DQN,
    restarts: int = BATCH_RESTARTS,
    seed_base: int = BATCH_SEED_BASE,
):
    """Resolve uma instancia com varios restarts e salva artefatos por restart.

    Para cada restart, constroi a instancia, monta heuristicas, opcionalmente
    carrega o DQN treinado, executa o ALNS e grava resultado textual, historico
    de iteracoes e resumo JSON. Retorna o resumo do melhor restart.
    """
    base = Path(instancia_path).stem
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    best_cost = float("inf")
    best_summary = None
    best_hist_csv = None
    best_summary_json = None

    for r in range(restarts):
        seed = seed_base + r
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        vrp = main_instance(
            num_clientes=DEFAULT_NUM_CLIENTES,
            num_depositos=DEFAULT_NUM_DEPOSITOS,
            capacidade_veiculo=DEFAULT_CAPACIDADE_VEICULO,
            tempo_maximo_rota=DEFAULT_TEMPO_MAXIMO_ROTA,
            arquivo_instancia=instancia_path,
        )
        calc = CalculadorDeCustos(vrp)
        apoio = ApoioALNS(vrp, calc, {"gamma_base": DEFAULT_GAMMA_BASE})
        destr, constr = build_heuristics(vrp, calc, apoio)

        alns = ALNS(
            problema_vrp=vrp,
            calculador_de_costos=calc,
            heuristicas_destrutivas=destr,
            heuristicas_construtivas=constr,
            num_iteracoes=num_iteracoes,
            use_3opt=use_3opt,
            use_dqn=use_dqn,
            state_dim=ALNS_STATE_DIM_DQN,
            action_dim=len(destr) * len(constr),
        )

        if use_dqn:
            alns.dqn_trainer.carregar_modelo(model_path)
            alns.set_modo_treino(False, fix_gamma=None, sem_SA=False)
            alns.dqn_trainer.q_network.eval()

        if r > 0:
            ids = vrp.ids_clientes[:]
            random.shuffle(ids)
            sol = []
            carga, rota = 0, []
            for cid in ids:
                demanda = vrp.demandas[vrp.id_para_indice_clientes[cid]]
                if carga + demanda <= vrp.capacidade_veiculo:
                    rota.append(cid)
                    carga += demanda
                else:
                    sol.append((0, rota))
                    rota = [cid]
                    carga = demanda
            if rota:
                sol.append((0, rota))

            sol = reparar_solucao_inicial(vrp, constr[0], sol)
            alns.solucao_atual = deepcopy(sol)
            alns.melhor_solucao = deepcopy(sol)
            alns.melhor_custo = calc.calcular_custo_total(sol)
            alns.custo_ref = max(1.0, alns.melhor_custo)

        t0 = time.time()
        melhor_solucao = alns.executar()
        total_time = time.time() - t0
        custo = calc.calcular_custo_total(melhor_solucao)

        out_prefix = f"{base}_r{r+1}"
        out_file = str(Path(out_dir) / f"{out_prefix}_resultado.txt")
        hist_csv = str(Path(out_dir) / f"{out_prefix}_iter_history.csv")
        summary_json = str(Path(out_dir) / f"{out_prefix}_summary.json")

        salvar_resultados(
            nome_arquivo=out_file,
            custo_objetivo=custo,
            rotas=[rota for rota in melhor_solucao if rota[1]],
            tempo_execucao=total_time,
            pairs=alns.pairs,
            uso_pairs=alns.uso_pairs,
            pair_weights=alns.pair_weights,
            calculador=calc,
        )
        alns.save_iteration_history_csv(hist_csv)
        summary = alns.build_run_summary(instance_name=base, total_time=total_time)
        alns.save_run_summary_json(summary_json, summary)

        if custo < best_cost:
            best_cost = custo
            best_summary = summary
            best_hist_csv = hist_csv
            best_summary_json = summary_json

    print(
        f"[{base}] BEST of {restarts} restarts: custo={best_cost:.2f} "
        f"| logs: {Path(best_hist_csv).name}, {Path(best_summary_json).name}"
    )

    return best_summary


def main_batch() -> None:
    """Executa o lote configurado em ``config.py`` e consolida estatisticas globais."""
    model_path = str(TRAIN_MODEL_PATH)
    padrao_glob = str(DEFAULT_SOLOMON_GLOB)
    out_dir = str(RESULTS_INSTANCES_DIR)

    if BATCH_USE_DQN and not Path(model_path).exists():
        print(f"Modelo DQN nao encontrado em: {model_path}")
        print("Rode `python run.py train` ou ajuste TRAIN_MODEL_PATH em config.py.")
        return

    arquivos = sorted(glob(padrao_glob))
    if not arquivos:
        print("Nenhuma instancia encontrada com o padrao:", padrao_glob)
        return

    summaries = []
    for inst in arquivos:
        try:
            summary = solve_one_instance(
                model_path,
                inst,
                out_dir,
                num_iteracoes=ALNS_NUM_ITERACOES_BATCH,
                use_3opt=BATCH_USE_3OPT,
                use_dqn=BATCH_USE_DQN,
                restarts=BATCH_RESTARTS,
                seed_base=BATCH_SEED_BASE,
            )
            if summary:
                summaries.append(summary)
        except Exception as e:
            print(f"Falhou em {inst}: {e}")

    if not summaries:
        return

    global_csv = Path(out_dir) / "_resumo_global.csv"
    with open(global_csv, "w", newline="") as f:
        cols = [
            "instance",
            "best_cost",
            "time_sec",
            "iterations",
            "accept_rate_better",
            "accept_rate_worse",
            "reject_rate",
            "final_temperature",
            "gamma_final",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({k: summary.get(k) for k in cols})

    costs = [s["best_cost"] for s in summaries]
    times = [s["time_sec"] for s in summaries]
    stats = {
        "n_instances": len(summaries),
        "cost_mean": float(sum(costs) / len(costs)),
        "cost_min": float(min(costs)),
        "cost_max": float(max(costs)),
        "time_mean": float(sum(times) / len(times)),
    }

    bks_path = Path(out_dir) / "bks.csv"
    if bks_path.exists():
        bks = {}
        with open(bks_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                bks[row["instance"]] = float(row["best_known"])
        gaps = []
        for summary in summaries:
            inst = summary["instance"]
            if inst in bks and bks[inst] > 0:
                gap = (summary["best_cost"] - bks[inst]) / bks[inst]
                gaps.append(gap)
        if gaps:
            stats["gap_mean"] = float(sum(gaps) / len(gaps))

    with open(Path(out_dir) / "_estatisticas_globais.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Resumo global salvo em: {global_csv} e _estatisticas_globais.json")


if __name__ == "__main__":
    main_batch()
