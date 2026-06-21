"""Centralized project configuration.

This module concentrates tunable parameters used by scripts, ALNS engine,
heuristics, RL training and output paths. Keeping values here reduces
scattered edits when experimenting with new settings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Base seed and global ALNS parameters
# ---------------------------------------------------------------------------
SEED = 42

FATOR_CONVERSAO_TEMPO = 1
ITERACOES_SEM_MELHORIA_LIMIT = 174
TAXA_REINICIALIZACAO = 0.34761625715776406
TEMPERATURA_INICIAL = 7.443251309478529
FATOR_RESFRIAMENTO = 0.9912071586118517
LIMIAR_TEMPERATURA = 0.001

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
INSTANCIAS_SOLOMON_DIR = DATA_DIR / "Instancias Solomon"
INSTANCIAS_GERAIS_DIR = DATA_DIR / "Instancias Gerais"
INSTANCIAS_GRANDE_PORTE_DIR = DATA_DIR / "Instancias de grande porte"

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_TRAIN_DIR = RESULTS_DIR / "results_train"
RESULTS_INSTANCES_DIR = RESULTS_DIR / "results_instances"
RESULTS_TUNING_DIR = RESULTS_DIR / "results_tuning"
GLOBAL_TUNED_CONFIG_PATH = RESULTS_TUNING_DIR / "global_best_config.json"

DEFAULT_INSTANCE_FILE = INSTANCIAS_SOLOMON_DIR / "C101-200.txt"
DEFAULT_SOLOMON_GLOB = INSTANCIAS_SOLOMON_DIR / "*.txt"
TRAIN_MODEL_PATH = RESULTS_TRAIN_DIR / "modelo_dqn.pth"
TRAIN_LOG_PATH = RESULTS_TRAIN_DIR / "log_treino.csv"
SINGLE_RUN_RESULT_PATH = RESULTS_INSTANCES_DIR / "single_run_resultado.txt"

# ---------------------------------------------------------------------------
# Default instance/problem parameters
# ---------------------------------------------------------------------------
DEFAULT_NUM_CLIENTES = 100
DEFAULT_NUM_DEPOSITOS = 1
DEFAULT_CAPACIDADE_VEICULO = 200
DEFAULT_TEMPO_MAXIMO_ROTA = 480
DEFAULT_GAMMA_BASE = 0.50
DEFAULT_PRECOMPUTE_KNN = 20

# ---------------------------------------------------------------------------
# ALNS defaults
# ---------------------------------------------------------------------------
ALNS_NUM_ITERACOES_MAIN = 50
ALNS_NUM_ITERACOES_TRAIN = 200
ALNS_NUM_ITERACOES_BATCH = 1000

ALNS_INIT_STATE_DIM = 6
ALNS_STATE_DIM_MAIN = 1
ALNS_STATE_DIM_DQN = 14
ALNS_PHI = 128

ALNS_TREINO_EPISODIOS_MAIN = 200
ALNS_TREINO_MAX_STEPS_MAIN = 20
ALNS_TESTE_EPISODIOS_MAIN = 100
ALNS_STEPS_SEM_MELHORIA_EP = 8

ALNS_PAIR_SCORE_OMEGA = (6.0, 3.0, 1.0)
ALNS_PAIR_WEIGHT_RHO = 0.9497360723394583
ALNS_PAIR_WEIGHT_NONUSE_BETA = 0.13631776308253168
ALNS_PAIR_SELECTION_TAU = 0.8688022443683956

ALNS_GAMMA_INIT_RATIO = 0.3272146029809588
ALNS_GAMMA_MIN_RATIO = 0.03395159344398077
ALNS_GAMMA_MAX_RATIO = 0.6608981796760042
ALNS_GAMMA_DECAY_ON_IMPROVEMENT = 0.9276648080489284
ALNS_GAMMA_GROWTH_ON_NO_IMPROVEMENT = 1.0213604839850792
ALNS_APOIO_GAMMA_STAGNATION_LIMIT = 10
ALNS_APOIO_GAMMA_GROWTH_FACTOR = 1.1

ALNS_REHEAT_FACTOR_DEFAULT = 1.2
ALNS_REHEAT_FACTOR_RESTART = 1.5
ALNS_OR_OPT_MAX_CHAIN = 3
ALNS_ROLLOUT_TOP_K = 5
ALNS_ROLLOUT_ENABLE = False
ALNS_ROLLOUT_DISABLE_N_CLIENTS = 120
ALNS_BUSCA_LOCAL_USE_3OPT_DEFAULT = False
ALNS_DEFAULT_USE_3OPT = False
ALNS_DEFAULT_USE_DQN = False
ALNS_SET_MODO_TREINO_SEM_SA_DEFAULT = True

# ---------------------------------------------------------------------------
# Local-search / repair / destroy defaults
# ---------------------------------------------------------------------------
LOCAL_SEARCH_TWO_OPT_MAX_ITER = 50
LOCAL_SEARCH_THREE_OPT_MAX_ITER = 50
LOCAL_SEARCH_MAX_ITER_TWO_OPT = 30
LOCAL_SEARCH_MAX_GLOBAL_ITERS = 5
LOCAL_SEARCH_THREE_OPT_MAX_ROUTE_SIZE = 60
LOCAL_SEARCH_ADAPTIVE_ENABLE = True
LOCAL_SEARCH_ADAPTIVE_N_LARGE = 120
LOCAL_SEARCH_ADAPTIVE_N_XL = 250
LOCAL_SEARCH_MAX_GLOBAL_ITERS_LARGE = 2
LOCAL_SEARCH_MAX_GLOBAL_ITERS_XL = 1
LOCAL_SEARCH_TWO_OPT_MAX_ITER_LARGE = 15
LOCAL_SEARCH_TWO_OPT_MAX_ITER_XL = 8
LOCAL_SEARCH_THREE_OPT_MAX_ITER_LARGE = 8
LOCAL_SEARCH_THREE_OPT_MAX_ITER_XL = 3
LOCAL_SEARCH_THREE_OPT_MAX_ROUTE_SIZE_LARGE = 30
LOCAL_SEARCH_THREE_OPT_MAX_ROUTE_SIZE_XL = 20
LOCAL_SEARCH_USE_3OPT = True
LARGE_INSTANCE_FAST_MODE = True
LARGE_INSTANCE_DISABLE_3OPT_N = LOCAL_SEARCH_ADAPTIVE_N_LARGE
LARGE_INSTANCE_SKIP_LOCAL_SEARCH_ENABLE = True
LARGE_INSTANCE_SKIP_LOCAL_SEARCH_N = LOCAL_SEARCH_ADAPTIVE_N_XL
LARGE_INSTANCE_SKIP_LOCAL_SEARCH_WORSE_RATIO = 0.08
LARGE_INSTANCE_FORCE_LOCAL_SEARCH_EVERY = 25
LARGE_INSTANCE_WARM_START_MIN_N = LOCAL_SEARCH_ADAPTIVE_N_LARGE
REPAIR_TOP_EXTRA_POSITIONS = 3
REPAIR_REGRET_DEFAULT_K = 3
REPAIR_TIME_ORIENTED_ALPHA_COST = 1.0
REPAIR_TIME_ORIENTED_BETA_DELAY = 0.4
REPAIR_TIME_ORIENTED_GAMMA_WAIT = 0.2
REPAIR_SLACK_PRESERVING_WEIGHT = 0.2
REPAIR_NOISE_LEVEL = 0.15
REPAIR_LOAD_BALANCE_WEIGHT = 0.6
REPAIR_RELATEDNESS_TW_WEIGHT = 0.01
REPAIR_RELATEDNESS_DEMAND_WEIGHT = 0.2
REPAIR_ADAPTIVE_SPARSE_THRESHOLD = 0.35
REPAIR_ADAPTIVE_TIGHT_WINDOW = 60.0
REPAIR_ADAPTIVE_TIGHT_RATIO_THRESHOLD = 0.4
REPAIR_ADAPTIVE_IMBALANCE_THRESHOLD = 0.35
REPAIR_DEFERRED_STUCK_FACTOR = 2
DESTROY_RANDOMIZED_WORST_TOP_K = 5
DESTROY_FORBIDDEN_RANDOM_MIN_ITERS = 5
DESTROY_FACILITY_CLOSE_REMOVE_ALL = False
VRP_TEMPO_MAXIMO_ROTA_INF = float("inf")
VRP_CONSIDERAR_RETORNO_DEFAULT = True
VRP_PLOT_SHOW_DEFAULT = False

# ---------------------------------------------------------------------------
# DQN defaults
# ---------------------------------------------------------------------------
QNETWORK_HIDDEN_DIM = 128

DQN_TRAINER_LR_PARAM = 0.0009454306819536165
DQN_TRAINER_OPTIMIZER_LR = 0.0009454306819536165
DQN_TRAINER_GAMMA = 0.9592671899355066
DQN_TRAINER_BUFFER_CAPACITY = 50000
DQN_TRAINER_BATCH_SIZE = 128
DQN_TRAINER_TARGET_UPDATE_FREQ = 425
DQN_TRAINER_TAU = 0.0018891200276189384
DQN_TRAINER_MAX_GRAD_NORM = 5.272849409727812

# Policy architecture for operator selection.
# - "pair": single-head action over destroy/repair pairs
# - "two_head": two-head action over (destroy, repair) independently
DQN_POLICY_MODE = "pair"

# Replay strategy.
DQN_REPLAY_STRATIFIED = True
DQN_REPLAY_MIN_PER_STRATUM = 1

# Confidence-gating: if model confidence is low, fallback to roulette policy.
DQN_CONFIDENCE_GATE_ENABLE = True
DQN_CONFIDENCE_GATE_THRESHOLD = 0.05
DQN_CONFIDENCE_GATE_MIN_EPISODE = 0

DQN_ENV_MAX_STEPS_PER_EPISODE = 20
DQN_ENV_EPSILON_START = 1.0
DQN_ENV_EPSILON_FINAL = 0.05
DQN_ENV_EPSILON_DECAY = 0.990
DQN_ENV_LOG_EVERY = 50

DQN_SYNTH_EPSILON_START = 1.0
DQN_SYNTH_EPSILON_FINAL = 0.01
DQN_SYNTH_EPSILON_DECAY = 0.990

# ---------------------------------------------------------------------------
# Script defaults
# ---------------------------------------------------------------------------
TRAIN_NUM_EPISODIOS = 593
TRAIN_MAX_STEPS_PER_EPISODE = 24
TRAIN_EPSILON_START = 0.9802857225639665
TRAIN_EPSILON_FINAL = 0.062435616638630745
TRAIN_EPSILON_DECAY = 0.9877143867458308
TRAIN_LOG_EVERY = 50
TRAIN_TEST_EPISODIOS = 50
TRAIN_USE_3OPT = True
TRAIN_USE_DQN = True

# Validation/early-stop defaults for DQN training.
TRAIN_VALIDATION_RATIO = 0.2
TRAIN_VALIDATION_INTERVAL_EPISODES = 25
TRAIN_VALIDATION_PATIENCE = 8
TRAIN_VALIDATION_MAX_INSTANCES = 0
TRAIN_VALIDATION_EARLY_STOP_MIN_EPISODES = 150
TRAIN_VALIDATION_IMPROVEMENT_DELTA = 1e-6

# Hybrid reward schedule defaults (phase A/B/C).
TRAIN_REWARD_PHASE_SPLIT_1 = 0.33
TRAIN_REWARD_PHASE_SPLIT_2 = 0.66
TRAIN_REWARD_DENSE_WEIGHTS = (0.8, 0.5, 0.2)
TRAIN_REWARD_TERMINAL_WEIGHTS = (0.2, 0.5, 0.8)
TRAIN_REWARD_TERMINAL_CLIP = 1.0

BATCH_RESTARTS = 1
BATCH_SEED_BASE = SEED
BATCH_USE_3OPT = True
BATCH_USE_DQN = True

# ---------------------------------------------------------------------------
# Heuristics factory toggles
# ---------------------------------------------------------------------------
# Keep disabled by default to preserve current action-space size for trained DQN models.
HEURISTICS_ENABLE_EXTENDED_REPAIRS = True
HEURISTICS_ENABLE_EXTENDED_DESTROYS = True

# ---------------------------------------------------------------------------
# Tuned ALNS params helpers
# ---------------------------------------------------------------------------
ALNS_TUNED_PARAM_TO_ENGINE_CONST = {
    "temp_init": "TEMPERATURA_INICIAL",
    "cooling": "FATOR_RESFRIAMENTO",
    "iter_no_improvement_limit": "ITERACOES_SEM_MELHORIA_LIMIT",
    "reinit_rate": "TAXA_REINICIALIZACAO",
    "gamma_init_ratio": "ALNS_GAMMA_INIT_RATIO",
    "gamma_min_ratio": "ALNS_GAMMA_MIN_RATIO",
    "gamma_max_ratio": "ALNS_GAMMA_MAX_RATIO",
    "gamma_decay_on_improvement": "ALNS_GAMMA_DECAY_ON_IMPROVEMENT",
    "gamma_growth_on_no_improvement": "ALNS_GAMMA_GROWTH_ON_NO_IMPROVEMENT",
    "phi": "ALNS_PHI",
    "pair_weight_rho": "ALNS_PAIR_WEIGHT_RHO",
    "pair_nonuse_beta": "ALNS_PAIR_WEIGHT_NONUSE_BETA",
    "pair_selection_tau": "ALNS_PAIR_SELECTION_TAU",
}


def _safe_family_dir_name(family_name: str) -> str:
    """Normalize family display name into results directory naming convention."""
    return family_name.strip().replace(" ", "_")


def _coerce_tuned_params(params: dict[str, Any]) -> dict[str, float | int]:
    """Coerce tuned parameter values to stable numeric types."""
    out: dict[str, float | int] = {}
    for key, value in params.items():
        if key not in ALNS_TUNED_PARAM_TO_ENGINE_CONST:
            continue
        if key in {"iter_no_improvement_limit", "phi"}:
            out[key] = int(round(float(value)))
        else:
            out[key] = float(value)
    return out


def load_global_tuned_params(global_best_path: Path | None = None) -> dict[str, float | int]:
    """Load global best tuned ALNS params from ``global_best_config.json``."""
    path = global_best_path or GLOBAL_TUNED_CONFIG_PATH
    if not Path(path).exists():
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return _coerce_tuned_params(payload.get("best_params", {}))


def load_family_tuned_params(
    family_name: str,
    tuning_dir: Path | None = None,
) -> dict[str, float | int]:
    """Load tuned ALNS params from ``results_tuning/<family>/best_config.json``."""
    root = tuning_dir or RESULTS_TUNING_DIR
    candidates = [
        root / family_name / "best_config.json",
        root / _safe_family_dir_name(family_name) / "best_config.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        params = _coerce_tuned_params(payload.get("best_params", {}))
        if params:
            return params
    return {}


def infer_family_from_resolved_instance_path(instance_path: str | Path) -> str | None:
    """Infer instance family name from a resolved instance filesystem path."""
    path = Path(instance_path)
    parts = list(path.parts)
    parts_lower = [p.lower() for p in parts]

    if "instancias solomon" in parts_lower:
        return "Solomon"

    if "instancias gerais" in parts_lower:
        idx = parts_lower.index("instancias gerais")
        if idx + 1 < len(parts):
            family = parts[idx + 1]
            # Keep display name with spaces for matching human-readable family names.
            return "Set A" if family.lower() == "set a" else family

    return None
