"""Ponto de entrada principal para executar ALNS-DQN via linha de comando.

Este arquivo resolve o caminho de `src/`, expoe argumentos de CLI e delega a execucao
para os fluxos de treino e execucao de instancias."""

from pathlib import Path
import argparse
from contextlib import contextmanager
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import alns_dqn.alns.engine as engine_mod
from alns_dqn.alns.engine import main_alns
from alns_dqn.config import (
    ALNS_TUNED_PARAM_TO_ENGINE_CONST,
    GLOBAL_TUNED_CONFIG_PATH,
    RESULTS_TUNING_DIR,
    TRAIN_LOG_PATH,
    TRAIN_MODEL_PATH,
    infer_family_from_resolved_instance_path,
    load_family_tuned_params,
    load_global_tuned_params,
)
from alns_dqn.io.instance_reader import resolver_arquivo_instancia


def _coerce_engine_value(const_name: str, value: float | int) -> float | int:
    """Coerce runtime engine constants to expected numeric type."""
    if const_name in {"ITERACOES_SEM_MELHORIA_LIMIT", "ALNS_PHI"}:
        return int(round(float(value)))
    return float(value)


@contextmanager
def _patched_alns_engine_params(params: dict[str, float | int]):
    """Temporarily patch ALNS engine constants with tuned parameters."""
    if not params:
        yield
        return

    old_values: dict[str, float | int] = {}
    try:
        for p_key, const_name in ALNS_TUNED_PARAM_TO_ENGINE_CONST.items():
            if p_key not in params:
                continue
            if not hasattr(engine_mod, const_name):
                continue
            old_values[const_name] = getattr(engine_mod, const_name)
            setattr(engine_mod, const_name, _coerce_engine_value(const_name, params[p_key]))
        yield
    finally:
        for const_name, old in old_values.items():
            setattr(engine_mod, const_name, old)


def _cmd_train(args: argparse.Namespace) -> None:
    """Executa o pipeline de treino principal do projeto."""
    train_script = ROOT / "scripts" / "train-dqn.py"
    cmd = [sys.executable, str(train_script)]

    if args.multi_instance:
        cmd.append("--multi-instance")
    if args.instance is not None:
        cmd.extend(["--instance", str(args.instance)])
    if args.families is not None:
        cmd.extend(["--families", str(args.families)])
    if args.max_instances_per_family is not None:
        cmd.extend(["--max-instances-per-family", str(args.max_instances_per_family)])
    if args.instances_file is not None:
        cmd.extend(["--instances-file", str(args.instances_file)])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    if args.episodes_total is not None:
        cmd.extend(["--episodes-total", str(args.episodes_total)])
    if args.max_steps_per_episode is not None:
        cmd.extend(["--max-steps-per-episode", str(args.max_steps_per_episode)])
    if args.epsilon_start is not None:
        cmd.extend(["--epsilon-start", str(args.epsilon_start)])
    if args.epsilon_final is not None:
        cmd.extend(["--epsilon-final", str(args.epsilon_final)])
    if args.epsilon_decay is not None:
        cmd.extend(["--epsilon-decay", str(args.epsilon_decay)])
    if args.validation_ratio is not None:
        cmd.extend(["--validation-ratio", str(args.validation_ratio)])
    if args.validation_interval_episodes is not None:
        cmd.extend(["--validation-interval-episodes", str(args.validation_interval_episodes)])
    if args.validation_patience is not None:
        cmd.extend(["--validation-patience", str(args.validation_patience)])
    if args.validation_max_instances is not None:
        cmd.extend(["--validation-max-instances", str(args.validation_max_instances)])
    if args.validation_num_iteracoes is not None:
        cmd.extend(["--validation-num-iteracoes", str(args.validation_num_iteracoes)])
    if args.validation_csv is not None:
        cmd.extend(["--validation-csv", str(args.validation_csv)])
    if args.best_model_path is not None:
        cmd.extend(["--best-model-path", str(args.best_model_path)])
    if args.validation_improvement_delta is not None:
        cmd.extend(["--validation-improvement-delta", str(args.validation_improvement_delta)])
    if args.early_stop_min_episodes is not None:
        cmd.extend(["--early-stop-min-episodes", str(args.early_stop_min_episodes)])
    if args.disable_early_stop:
        cmd.append("--disable-early-stop")
    if args.checkpoint_interval_episodes is not None:
        cmd.extend(["--checkpoint-interval-episodes", str(args.checkpoint_interval_episodes)])
    if args.checkpoint_path is not None:
        cmd.extend(["--checkpoint-path", str(args.checkpoint_path)])
    if args.resume_model_path is not None:
        cmd.extend(["--resume-model-path", str(args.resume_model_path)])
    if args.resume_from_log:
        cmd.append("--resume-from-log")
    if args.train_order is not None:
        cmd.extend(["--train-order", str(args.train_order)])
    if args.reward_phase_split_1 is not None:
        cmd.extend(["--reward-phase-split-1", str(args.reward_phase_split_1)])
    if args.reward_phase_split_2 is not None:
        cmd.extend(["--reward-phase-split-2", str(args.reward_phase_split_2)])
    if args.reward_dense_weights is not None:
        cmd.extend(["--reward-dense-weights", str(args.reward_dense_weights)])
    if args.reward_terminal_weights is not None:
        cmd.extend(["--reward-terminal-weights", str(args.reward_terminal_weights)])
    if args.reward_terminal_clip is not None:
        cmd.extend(["--reward-terminal-clip", str(args.reward_terminal_clip)])
    if args.num_iteracoes_train is not None:
        cmd.extend(["--num-iteracoes-train", str(args.num_iteracoes_train)])
    if args.model_path is not None:
        cmd.extend(["--model-path", str(args.model_path)])
    if args.log_csv is not None:
        cmd.extend(["--log-csv", str(args.log_csv)])
    if args.test_episodes is not None:
        cmd.extend(["--test-episodes", str(args.test_episodes)])
    if args.use_3opt:
        cmd.append("--use-3opt")
    if args.no_3opt:
        cmd.append("--no-3opt")
    if args.respect_config_dqn_flag:
        cmd.append("--respect-config-dqn-flag")

    subprocess.run(cmd, check=True)


def _cmd_train_families(args: argparse.Namespace) -> None:
    """Executa treino independente por familia (um modelo por familia)."""
    train_script = ROOT / "scripts" / "train-dqn-families.py"
    cmd = [sys.executable, str(train_script)]

    if args.families is not None:
        cmd.extend(["--families", str(args.families)])
    if args.max_instances_per_family is not None:
        cmd.extend(["--max-instances-per-family", str(args.max_instances_per_family)])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    if args.episodes_total is not None:
        cmd.extend(["--episodes-total", str(args.episodes_total)])
    if args.max_steps_per_episode is not None:
        cmd.extend(["--max-steps-per-episode", str(args.max_steps_per_episode)])
    if args.num_iteracoes_train is not None:
        cmd.extend(["--num-iteracoes-train", str(args.num_iteracoes_train)])
    if args.epsilon_start is not None:
        cmd.extend(["--epsilon-start", str(args.epsilon_start)])
    if args.epsilon_final is not None:
        cmd.extend(["--epsilon-final", str(args.epsilon_final)])
    if args.epsilon_decay is not None:
        cmd.extend(["--epsilon-decay", str(args.epsilon_decay)])
    if args.validation_ratio is not None:
        cmd.extend(["--validation-ratio", str(args.validation_ratio)])
    if args.validation_interval_episodes is not None:
        cmd.extend(["--validation-interval-episodes", str(args.validation_interval_episodes)])
    if args.validation_patience is not None:
        cmd.extend(["--validation-patience", str(args.validation_patience)])
    if args.validation_max_instances is not None:
        cmd.extend(["--validation-max-instances", str(args.validation_max_instances)])
    if args.validation_num_iteracoes is not None:
        cmd.extend(["--validation-num-iteracoes", str(args.validation_num_iteracoes)])
    if args.validation_csv is not None:
        cmd.extend(["--validation-csv", str(args.validation_csv)])
    if args.best_model_path is not None:
        cmd.extend(["--best-model-path", str(args.best_model_path)])
    if args.validation_improvement_delta is not None:
        cmd.extend(["--validation-improvement-delta", str(args.validation_improvement_delta)])
    if args.early_stop_min_episodes is not None:
        cmd.extend(["--early-stop-min-episodes", str(args.early_stop_min_episodes)])
    if args.disable_early_stop:
        cmd.append("--disable-early-stop")
    if args.reward_phase_split_1 is not None:
        cmd.extend(["--reward-phase-split-1", str(args.reward_phase_split_1)])
    if args.reward_phase_split_2 is not None:
        cmd.extend(["--reward-phase-split-2", str(args.reward_phase_split_2)])
    if args.reward_dense_weights is not None:
        cmd.extend(["--reward-dense-weights", str(args.reward_dense_weights)])
    if args.reward_terminal_weights is not None:
        cmd.extend(["--reward-terminal-weights", str(args.reward_terminal_weights)])
    if args.reward_terminal_clip is not None:
        cmd.extend(["--reward-terminal-clip", str(args.reward_terminal_clip)])
    if args.test_episodes is not None:
        cmd.extend(["--test-episodes", str(args.test_episodes)])
    if args.output_dir is not None:
        cmd.extend(["--output-dir", str(args.output_dir)])
    if args.summary_csv is not None:
        cmd.extend(["--summary-csv", str(args.summary_csv)])
    if args.continue_on_error:
        cmd.append("--continue-on-error")
    if args.use_3opt:
        cmd.append("--use-3opt")
    if args.no_3opt:
        cmd.append("--no-3opt")
    if args.respect_config_dqn_flag:
        cmd.append("--respect-config-dqn-flag")

    subprocess.run(cmd, check=True)


def _cmd_execute_instance(args: argparse.Namespace) -> None:
    """Executa uma instancia com DQN (padrao) ou ALNS puro (--no-dqn)."""
    selected_instance = args.instance if args.instance is not None else args.instance_name
    use_dqn = not args.no_dqn
    model_path = Path(args.model_path)

    dqn_model_path = None
    if use_dqn:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modelo nao encontrado em '{model_path}'. Rode 'python run.py train' primeiro."
            )
        dqn_model_path = str(model_path)

    tuned_params: dict[str, float | int] = {}
    if args.alns_params_mode != "default":
        resolved_instance = None
        family_name = None
        try:
            resolved_instance = resolver_arquivo_instancia(selected_instance)
            family_name = infer_family_from_resolved_instance_path(resolved_instance)
        except Exception:
            # Fall back to global/default if we cannot resolve family from input.
            resolved_instance = None
            family_name = None

        if args.alns_params_mode == "global":
            tuned_params = load_global_tuned_params(Path(args.global_best_path))
            source = "global_best"
        else:
            source = "default"
            if family_name:
                tuned_params = load_family_tuned_params(
                    family_name=family_name,
                    tuning_dir=Path(args.tuning_dir),
                )
                if tuned_params:
                    source = f"family:{family_name}"
            if not tuned_params:
                tuned_params = load_global_tuned_params(Path(args.global_best_path))
                if tuned_params:
                    source = "global_best(fallback)"
            if not tuned_params:
                source = "default"

        if tuned_params:
            print(
                f"[run.py] ALNS tuned params ativo ({source}) "
                f"para instancia='{selected_instance}' "
                f"resolvida='{resolved_instance or 'NA'}'"
            )
        else:
            print(
                f"[run.py] Nenhum tuned params encontrado (mode={args.alns_params_mode}); "
                "usando parametros default do config."
            )

    with _patched_alns_engine_params(tuned_params):
        main_alns(
            use_3opt=args.use_3opt,
            use_dqn=use_dqn,
            filename=selected_instance,
            dqn_model_path=dqn_model_path,
            train_dqn_before_run=False,
            initial_solution_path=args.initial_solution,
            reference_solution_path=args.reference_solution,
        )


def _build_parser() -> argparse.ArgumentParser:
    """Monta parser principal com subcomandos de treino e execucao."""
    parser = argparse.ArgumentParser(description="Run ALNS-DQN")
    subparsers = parser.add_subparsers(dest="command", required=True)

    parser_train = subparsers.add_parser("train", help="Treina o modelo DQN.")
    parser_train.add_argument(
        "--instance",
        type=str,
        default=None,
        help="Instancia usada no treino single-instance (padrao do script se omitido).",
    )
    parser_train.add_argument(
        "--multi-instance",
        action="store_true",
        help="Ativa treino sequencial em multiplas instancias/familias.",
    )
    parser_train.add_argument(
        "--families",
        type=str,
        default="all",
        help="Familias separadas por virgula ou 'all' (modo multi-instance).",
    )
    parser_train.add_argument(
        "--max-instances-per-family",
        type=int,
        default=0,
        help="Limite por familia no modo multi-instance (<=0 usa todas).",
    )
    parser_train.add_argument(
        "--instances-file",
        type=str,
        default=None,
        help="CSV/TXT com lista explicita de instancias de treino.",
    )
    parser_train.add_argument("--seed", type=int, default=42, help="Seed de amostragem para treino multi-instance.")
    parser_train.add_argument("--episodes-total", type=int, default=None, help="Total de episodios de treino.")
    parser_train.add_argument(
        "--max-steps-per-episode",
        type=int,
        default=None,
        help="Passos maximos por episodio.",
    )
    parser_train.add_argument("--epsilon-start", type=float, default=None, help="Epsilon inicial.")
    parser_train.add_argument("--epsilon-final", type=float, default=None, help="Epsilon final.")
    parser_train.add_argument("--epsilon-decay", type=float, default=None, help="Decaimento do epsilon.")
    parser_train.add_argument(
        "--validation-ratio",
        type=float,
        default=None,
        help="Fracao das instancias selecionadas usada para validacao periodica.",
    )
    parser_train.add_argument(
        "--validation-interval-episodes",
        type=int,
        default=None,
        help="Executa validacao a cada N episodios globais.",
    )
    parser_train.add_argument(
        "--validation-patience",
        type=int,
        default=None,
        help="Paciencia de validacao para early-stop.",
    )
    parser_train.add_argument(
        "--validation-max-instances",
        type=int,
        default=None,
        help="Limite de instancias de validacao (<=0 usa todas).",
    )
    parser_train.add_argument(
        "--validation-num-iteracoes",
        type=int,
        default=None,
        help="Iteracoes ALNS por run de validacao.",
    )
    parser_train.add_argument(
        "--validation-csv",
        type=str,
        default=None,
        help="CSV de historico de validacao.",
    )
    parser_train.add_argument(
        "--best-model-path",
        type=str,
        default=None,
        help="Caminho do melhor checkpoint por validacao.",
    )
    parser_train.add_argument(
        "--validation-improvement-delta",
        type=float,
        default=None,
        help="Delta minimo para considerar melhora de validacao.",
    )
    parser_train.add_argument(
        "--early-stop-min-episodes",
        type=int,
        default=None,
        help="Nao aplica early-stop antes deste episodio global.",
    )
    parser_train.add_argument(
        "--disable-early-stop",
        action="store_true",
        help="Desativa early-stop por validacao.",
    )
    parser_train.add_argument(
        "--checkpoint-interval-episodes",
        type=int,
        default=None,
        help="Salva checkpoint periodico a cada N episodios globais.",
    )
    parser_train.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Caminho do checkpoint periodico latest.",
    )
    parser_train.add_argument(
        "--resume-model-path",
        type=str,
        default=None,
        help="Checkpoint DQN inicial para retomar treino.",
    )
    parser_train.add_argument(
        "--resume-from-log",
        action="store_true",
        help="Retoma a agenda de episodios a partir do --log-csv existente.",
    )
    parser_train.add_argument(
        "--train-order",
        type=str,
        default=None,
        choices=["input", "size_asc", "size_desc"],
        help="Ordem das instancias apos o split interno de validacao.",
    )
    parser_train.add_argument(
        "--reward-phase-split-1",
        type=float,
        default=None,
        help="Fim da fase A da recompensa hibrida (ratio [0,1]).",
    )
    parser_train.add_argument(
        "--reward-phase-split-2",
        type=float,
        default=None,
        help="Fim da fase B da recompensa hibrida (ratio [0,1]).",
    )
    parser_train.add_argument(
        "--reward-dense-weights",
        type=str,
        default=None,
        help="Pesos da recompensa densa por fase A,B,C (csv).",
    )
    parser_train.add_argument(
        "--reward-terminal-weights",
        type=str,
        default=None,
        help="Pesos da recompensa terminal por fase A,B,C (csv).",
    )
    parser_train.add_argument(
        "--reward-terminal-clip",
        type=float,
        default=None,
        help="Clip absoluto da recompensa terminal.",
    )
    parser_train.add_argument(
        "--num-iteracoes-train",
        type=int,
        default=None,
        help="Iteracoes ALNS por episodio no treino.",
    )
    parser_train.add_argument(
        "--model-path",
        type=str,
        default=str(TRAIN_MODEL_PATH),
        help=f"Caminho de saida do modelo treinado (padrao: {TRAIN_MODEL_PATH}).",
    )
    parser_train.add_argument(
        "--log-csv",
        type=str,
        default=str(TRAIN_LOG_PATH),
        help=f"Caminho do CSV de log do treino (padrao: {TRAIN_LOG_PATH}).",
    )
    parser_train.add_argument("--test-episodes", type=int, default=None, help="Episodios de teste apos treino.")
    train_3opt_group = parser_train.add_mutually_exclusive_group()
    train_3opt_group.add_argument("--use-3opt", action="store_true", help="Forca uso de 3-opt no treino.")
    train_3opt_group.add_argument("--no-3opt", action="store_true", help="Forca nao usar 3-opt no treino.")
    parser_train.add_argument(
        "--respect-config-dqn-flag",
        action="store_true",
        help="Aborta treino se TRAIN_USE_DQN=False no config.",
    )
    parser_train.set_defaults(handler=_cmd_train)

    parser_train_families = subparsers.add_parser(
        "train_families",
        aliases=["train-families", "train_family", "train-family"],
        help="Treina um modelo DQN por familia de instancia.",
    )
    parser_train_families.add_argument(
        "--families",
        type=str,
        default="all",
        help="Familias separadas por virgula ou 'all'.",
    )
    parser_train_families.add_argument(
        "--max-instances-per-family",
        type=int,
        default=0,
        help="Limite por familia (<=0 usa todas).",
    )
    parser_train_families.add_argument("--seed", type=int, default=42, help="Seed base.")
    parser_train_families.add_argument("--episodes-total", type=int, default=None, help="Total de episodios por familia.")
    parser_train_families.add_argument(
        "--max-steps-per-episode",
        type=int,
        default=None,
        help="Passos maximos por episodio.",
    )
    parser_train_families.add_argument(
        "--num-iteracoes-train",
        type=int,
        default=None,
        help="Iteracoes ALNS por episodio no treino.",
    )
    parser_train_families.add_argument("--epsilon-start", type=float, default=None, help="Epsilon inicial.")
    parser_train_families.add_argument("--epsilon-final", type=float, default=None, help="Epsilon final.")
    parser_train_families.add_argument("--epsilon-decay", type=float, default=None, help="Decaimento do epsilon.")
    parser_train_families.add_argument(
        "--validation-ratio",
        type=float,
        default=None,
        help="Fracao das instancias selecionadas usada para validacao periodica.",
    )
    parser_train_families.add_argument(
        "--validation-interval-episodes",
        type=int,
        default=None,
        help="Executa validacao a cada N episodios globais.",
    )
    parser_train_families.add_argument(
        "--validation-patience",
        type=int,
        default=None,
        help="Paciencia de validacao para early-stop.",
    )
    parser_train_families.add_argument(
        "--validation-max-instances",
        type=int,
        default=None,
        help="Limite de instancias de validacao (<=0 usa todas).",
    )
    parser_train_families.add_argument(
        "--validation-num-iteracoes",
        type=int,
        default=None,
        help="Iteracoes ALNS por run de validacao.",
    )
    parser_train_families.add_argument(
        "--validation-csv",
        type=str,
        default=None,
        help="CSV de historico de validacao.",
    )
    parser_train_families.add_argument(
        "--best-model-path",
        type=str,
        default=None,
        help="Caminho do melhor checkpoint por validacao.",
    )
    parser_train_families.add_argument(
        "--validation-improvement-delta",
        type=float,
        default=None,
        help="Delta minimo para considerar melhora de validacao.",
    )
    parser_train_families.add_argument(
        "--early-stop-min-episodes",
        type=int,
        default=None,
        help="Nao aplica early-stop antes deste episodio global.",
    )
    parser_train_families.add_argument(
        "--disable-early-stop",
        action="store_true",
        help="Desativa early-stop por validacao.",
    )
    parser_train_families.add_argument(
        "--reward-phase-split-1",
        type=float,
        default=None,
        help="Fim da fase A da recompensa hibrida (ratio [0,1]).",
    )
    parser_train_families.add_argument(
        "--reward-phase-split-2",
        type=float,
        default=None,
        help="Fim da fase B da recompensa hibrida (ratio [0,1]).",
    )
    parser_train_families.add_argument(
        "--reward-dense-weights",
        type=str,
        default=None,
        help="Pesos da recompensa densa por fase A,B,C (csv).",
    )
    parser_train_families.add_argument(
        "--reward-terminal-weights",
        type=str,
        default=None,
        help="Pesos da recompensa terminal por fase A,B,C (csv).",
    )
    parser_train_families.add_argument(
        "--reward-terminal-clip",
        type=float,
        default=None,
        help="Clip absoluto da recompensa terminal.",
    )
    parser_train_families.add_argument("--test-episodes", type=int, default=None, help="Episodios de teste por familia.")
    parser_train_families.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Diretorio base de saida (um subdiretorio por familia).",
    )
    parser_train_families.add_argument(
        "--summary-csv",
        type=str,
        default=None,
        help="CSV de resumo dos treinos por familia.",
    )
    parser_train_families.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continua para as proximas familias se uma falhar.",
    )
    train_families_3opt_group = parser_train_families.add_mutually_exclusive_group()
    train_families_3opt_group.add_argument("--use-3opt", action="store_true", help="Forca uso de 3-opt no treino.")
    train_families_3opt_group.add_argument("--no-3opt", action="store_true", help="Forca nao usar 3-opt no treino.")
    parser_train_families.add_argument(
        "--respect-config-dqn-flag",
        action="store_true",
        help="Aborta treino se TRAIN_USE_DQN=False no config.",
    )
    parser_train_families.set_defaults(handler=_cmd_train_families)

    parser_execute = subparsers.add_parser(
        "execute_instance",
        aliases=["execute-instance", "execute"],
        help="Executa uma instancia com DQN (padrao) ou ALNS puro.",
    )
    instance_group = parser_execute.add_mutually_exclusive_group(required=True)
    instance_group.add_argument(
        "--instance",
        type=str,
        default=None,
        help="Caminho da instancia (absoluto ou relativo).",
    )
    instance_group.add_argument(
        "--instance-name",
        type=str,
        default=None,
        help=(
            "Nome/base da instancia para resolucao automatica em data/, "
            "ex.: C101-200, B-n31-k5.vrp, Loggi-n401-k23.vrp."
        ),
    )
    parser_execute.add_argument("--use-3opt", action="store_true", help="Ativa 3-opt")
    parser_execute.add_argument(
        "--no-dqn",
        action="store_true",
        help="Desativa DQN e executa apenas ALNS (nao requer --model-path).",
    )
    parser_execute.add_argument(
        "--model-path",
        type=str,
        default=str(TRAIN_MODEL_PATH),
        help=f"Caminho do modelo treinado (usado quando DQN ativo; padrao: {TRAIN_MODEL_PATH}).",
    )
    parser_execute.add_argument(
        "--alns-params-mode",
        type=str,
        default="family",
        choices=["default", "global", "family"],
        help=(
            "Modo de aplicacao de hiperparametros ALNS: "
            "'default' usa config.py, 'global' usa global_best_config.json, "
            "'family' tenta best da familia e faz fallback para global."
        ),
    )
    parser_execute.add_argument(
        "--tuning-dir",
        type=str,
        default=str(RESULTS_TUNING_DIR),
        help=f"Diretorio com resultados do tuning por familia (padrao: {RESULTS_TUNING_DIR}).",
    )
    parser_execute.add_argument(
        "--global-best-path",
        type=str,
        default=str(GLOBAL_TUNED_CONFIG_PATH),
        help=f"Caminho do global_best_config.json (padrao: {GLOBAL_TUNED_CONFIG_PATH}).",
    )
    parser_execute.add_argument(
        "--initial-solution",
        type=str,
        default=None,
        help=(
            "Arquivo .sol usado como solucao inicial somente em instancias de grande porte "
            "(ignorado abaixo do limiar configurado)."
        ),
    )
    parser_execute.add_argument(
        "--reference-solution",
        type=str,
        default=None,
        help="Arquivo .sol usado para calcular gap e melhoria no summary.json de grande porte.",
    )
    parser_execute.set_defaults(handler=_cmd_execute_instance)
    return parser


def main() -> None:
    """Orquestra o fluxo principal de execucao do script."""
    parser = _build_parser()
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
