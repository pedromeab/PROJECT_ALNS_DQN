"""Leitura de instancias VRP em formatos Solomon e VRPLIB/CVRPLIB.

Converte diferentes formatos de arquivo para uma estrutura normalizada consumida por
`VRP_instance`, incluindo suporte a `EDGE_WEIGHT_SECTION`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from ..config import (
    INSTANCIAS_GERAIS_DIR,
    INSTANCIAS_SOLOMON_DIR,
    PROJECT_ROOT,
    VRP_TEMPO_MAXIMO_ROTA_INF,
)


_SECTION_NAMES = {
    "NODE_COORD_SECTION",
    "DEMAND_SECTION",
    "DEPOT_SECTION",
    "EDGE_WEIGHT_SECTION",
    "DISPLAY_DATA_SECTION",
}


def _read_lines_with_fallback(path: Path) -> List[str]:
    """Read text lines with simple encoding fallback."""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=enc).splitlines()
        except UnicodeDecodeError:
            continue
    return path.read_text().splitlines()


def resolver_arquivo_instancia(instancia: str) -> str:
    """Resolve instance identifier/path to a concrete file path.

    Accepted inputs:
    - absolute path
    - relative path
    - bare name with extension (e.g. "B-n31-k5.vrp")
    - bare stem without extension (e.g. "C101-200")
    """
    raw = Path(instancia)

    if raw.exists():
        return str(raw.resolve())

    project_relative = (PROJECT_ROOT / raw).resolve()
    if project_relative.exists():
        return str(project_relative)

    stem = raw.stem if raw.suffix else raw.name
    name_with_suffix = raw.name if raw.suffix else ""

    prioritized: List[Path] = []

    if not raw.suffix:
        prioritized.extend(
            [
                INSTANCIAS_SOLOMON_DIR / f"{stem}.txt",
                INSTANCIAS_SOLOMON_DIR / f"{stem}.vrp",
                INSTANCIAS_GERAIS_DIR / f"{stem}.vrp",
                INSTANCIAS_GERAIS_DIR / f"{stem}.txt",
            ]
        )
    else:
        prioritized.extend(
            [
                INSTANCIAS_SOLOMON_DIR / name_with_suffix,
                INSTANCIAS_GERAIS_DIR / name_with_suffix,
            ]
        )

    for cand in prioritized:
        if cand.exists():
            return str(cand.resolve())

    matches: List[Path] = []
    roots = [INSTANCIAS_SOLOMON_DIR, INSTANCIAS_GERAIS_DIR]
    if raw.suffix:
        for root in roots:
            matches.extend(root.rglob(name_with_suffix))
    else:
        for root in roots:
            matches.extend(root.rglob(f"{stem}.txt"))
            matches.extend(root.rglob(f"{stem}.vrp"))

    if matches:
        # Prefer shortest relative path for deterministic behavior.
        match = sorted(matches, key=lambda p: (len(str(p)), str(p)))[0]
        return str(match.resolve())

    raise FileNotFoundError(
        f"Instancia nao encontrada: {instancia}. "
        f"Buscado em {INSTANCIAS_SOLOMON_DIR} e {INSTANCIAS_GERAIS_DIR}."
    )


def _parse_solomon(lines: List[str]) -> Dict[str, Any]:
    """Parse Solomon-style text instance (CUST NO. table)."""
    capacity = None
    for i, line in enumerate(lines):
        if line.strip().upper() == "CAPACITY":
            for nxt in lines[i + 1 : i + 8]:
                t = nxt.strip()
                if not t:
                    continue
                try:
                    capacity = int(float(t.split()[0]))
                    break
                except ValueError:
                    continue
            break

    idx_header = None
    for i, line in enumerate(lines):
        if "CUST NO." in line.upper():
            idx_header = i
            break
    if idx_header is None:
        raise ValueError("Cabecalho 'CUST NO.' nao encontrado.")

    ids: List[str] = []
    x_coords: List[float] = []
    y_coords: List[float] = []
    demands: List[int] = []
    ready_times: List[float] = []
    due_dates: List[float] = []
    service_times: List[float] = []

    for raw in lines[idx_header + 1 :]:
        parts = raw.split()
        if len(parts) < 7:
            continue
        try:
            cust_no = int(float(parts[0]))
            x = float(parts[1])
            y = float(parts[2])
            demand = int(round(float(parts[3])))
            ready = float(parts[4])
            due = float(parts[5])
            service = float(parts[6])
        except ValueError:
            continue

        ids.append(f"C{cust_no}")
        x_coords.append(x)
        y_coords.append(y)
        demands.append(demand)
        ready_times.append(ready)
        due_dates.append(due)
        service_times.append(service)

    if not ids:
        raise ValueError("Nenhuma linha valida de cliente/deposito encontrada no formato Solomon.")

    depot_due = due_dates[0]
    tempo_maximo_rota = depot_due if depot_due > 0 else VRP_TEMPO_MAXIMO_ROTA_INF

    data: Dict[str, Any] = {
        "ids_clientes": ids[1:],
        "ids_depositos": [ids[0]],
        "posicoes_clientes": np.column_stack((x_coords[1:], y_coords[1:])),
        "posicoes_depositos": np.array([[x_coords[0], y_coords[0]]], dtype=float),
        "demandas": demands[1:],
        "tempos_servico": service_times[1:],
        "janelas_tempo": [(ready_times[i], due_dates[i]) for i in range(1, len(ready_times))],
        "tempo_maximo_rota": float(tempo_maximo_rota),
    }
    if capacity is not None:
        data["capacidade_veiculo"] = int(capacity)
    return data


def _split_vrplib(lines: Iterable[str]) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Split VRPLIB file into header map and named sections."""
    header: Dict[str, str] = {}
    sections: Dict[str, List[str]] = {}
    current_section: str | None = None

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        upper = line.upper()
        if upper == "EOF":
            break

        if upper in _SECTION_NAMES or upper.endswith("_SECTION"):
            current_section = upper
            sections.setdefault(current_section, [])
            continue

        if current_section is None:
            if ":" in line:
                k, v = line.split(":", 1)
                header[k.strip().upper()] = v.strip().strip('"')
            else:
                parts = line.split()
                if len(parts) >= 2:
                    header[parts[0].strip().upper()] = " ".join(parts[1:]).strip().strip('"')
            continue

        sections[current_section].append(line)

    return header, sections


def _edge_weights_to_matrix(tokens: List[float], n: int, fmt: str) -> np.ndarray:
    """Build distance matrix from EDGE_WEIGHT_SECTION tokens."""
    fmt = fmt.upper().strip()
    mat = np.zeros((n, n), dtype=float)
    idx = 0

    def take() -> float:
        """Return next token as float, advancing index and validating bounds."""
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError("EDGE_WEIGHT_SECTION insuficiente para o formato informado.")
        val = float(tokens[idx])
        idx += 1
        return val

    if fmt == "FULL_MATRIX":
        for i in range(n):
            for j in range(n):
                mat[i, j] = take()
        return mat

    if fmt == "LOWER_ROW":
        for i in range(1, n):
            for j in range(i):
                v = take()
                mat[i, j] = v
                mat[j, i] = v
        return mat

    if fmt == "UPPER_ROW":
        for i in range(n - 1):
            for j in range(i + 1, n):
                v = take()
                mat[i, j] = v
                mat[j, i] = v
        return mat

    if fmt == "LOWER_DIAG_ROW":
        for i in range(n):
            for j in range(i + 1):
                v = take()
                mat[i, j] = v
                mat[j, i] = v
        return mat

    if fmt == "UPPER_DIAG_ROW":
        for i in range(n):
            for j in range(i, n):
                v = take()
                mat[i, j] = v
                mat[j, i] = v
        return mat

    raise ValueError(f"EDGE_WEIGHT_FORMAT nao suportado: {fmt}")


def _classical_mds_2d(dist_matrix: np.ndarray) -> np.ndarray:
    """Approximate 2D coordinates from a distance matrix via classical MDS."""
    n = dist_matrix.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=float)
    if n == 1:
        return np.zeros((1, 2), dtype=float)

    d2 = np.square(dist_matrix)
    ident = np.eye(n)
    ones = np.ones((n, n), dtype=float) / n
    j = ident - ones
    b = -0.5 * (j @ d2 @ j)

    evals, evecs = np.linalg.eigh(b)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    keep = [i for i, ev in enumerate(evals) if ev > 1e-12][:2]
    if not keep:
        return np.zeros((n, 2), dtype=float)

    vals = np.sqrt(evals[keep])
    coords = evecs[:, keep] * vals
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros((n, 1), dtype=float)])
    return coords.astype(float)


def _parse_vrplib(lines: List[str]) -> Dict[str, Any]:
    """Parse CVRPLIB/VRPLIB instances, including EDGE_WEIGHT_SECTION."""
    header, sections = _split_vrplib(lines)

    dimension = int(float(header.get("DIMENSION", "0")))
    if dimension <= 0:
        raise ValueError("DIMENSION invalido ou ausente no arquivo VRPLIB.")

    capacity_raw = header.get("CAPACITY")
    capacity = int(float(capacity_raw)) if capacity_raw is not None else None

    # Coordinates (optional in EXPLICIT instances)
    coords: Dict[int, Tuple[float, float]] = {}
    for line in sections.get("NODE_COORD_SECTION", []):
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            nid = int(float(parts[0]))
            x = float(parts[1])
            y = float(parts[2])
        except ValueError:
            continue
        coords[nid] = (x, y)

    # Demands
    demands_by_id: Dict[int, int] = {}
    for line in sections.get("DEMAND_SECTION", []):
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            nid = int(float(parts[0]))
            dem = int(round(float(parts[1])))
        except ValueError:
            continue
        demands_by_id[nid] = dem

    # Depots
    depot_ids: List[int] = []
    for line in sections.get("DEPOT_SECTION", []):
        token = line.split()[0]
        try:
            did = int(float(token))
        except ValueError:
            continue
        if did == -1:
            break
        depot_ids.append(did)
    if not depot_ids:
        depot_ids = [1]

    all_ids = list(range(1, dimension + 1))
    depot_set = set(depot_ids)
    client_ids = [nid for nid in all_ids if nid not in depot_set]

    edge_weight_type = header.get("EDGE_WEIGHT_TYPE", "").upper().strip()
    edge_weight_format = header.get("EDGE_WEIGHT_FORMAT", "FULL_MATRIX").upper().strip()

    distancias_override = None
    if "EDGE_WEIGHT_SECTION" in sections and edge_weight_type == "EXPLICIT":
        tokens: List[float] = []
        for line in sections["EDGE_WEIGHT_SECTION"]:
            for token in line.split():
                try:
                    tokens.append(float(token))
                except ValueError:
                    pass

        matrix = _edge_weights_to_matrix(tokens, dimension, edge_weight_format)
        order = depot_ids + client_ids
        old_idx = [nid - 1 for nid in order]
        distancias_override = matrix[np.ix_(old_idx, old_idx)]

    # Positions
    if coords:
        # Missing coordinate IDs fallback to zeros to preserve dimensional consistency.
        pos_depositos = np.array([coords.get(d, (0.0, 0.0)) for d in depot_ids], dtype=float)
        pos_clientes = np.array([coords.get(c, (0.0, 0.0)) for c in client_ids], dtype=float)
    elif distancias_override is not None:
        embedded = _classical_mds_2d(distancias_override)
        nd = len(depot_ids)
        pos_depositos = embedded[:nd]
        pos_clientes = embedded[nd:]
    else:
        raise ValueError(
            "Instancia VRPLIB sem NODE_COORD_SECTION e sem EDGE_WEIGHT_SECTION EXPLICIT suportado."
        )

    data: Dict[str, Any] = {
        "ids_clientes": [f"C{cid}" for cid in client_ids],
        "ids_depositos": [f"D{did}" for did in depot_ids],
        "posicoes_clientes": pos_clientes,
        "posicoes_depositos": pos_depositos,
        "demandas": [demands_by_id.get(cid, 0) for cid in client_ids],
        "tempos_servico": [0.0] * len(client_ids),
        "janelas_tempo": [(0.0, float(VRP_TEMPO_MAXIMO_ROTA_INF))] * len(client_ids),
        "tempo_maximo_rota": float(VRP_TEMPO_MAXIMO_ROTA_INF),
    }

    if capacity is not None:
        data["capacidade_veiculo"] = int(capacity)
    if distancias_override is not None:
        data["distancias_override"] = distancias_override

    return data


def ler_instancia_arquivo(filename: str) -> Dict[str, Any]:
    """Read and normalize a Solomon or VRPLIB/CVRPLIB instance file."""
    resolved = Path(resolver_arquivo_instancia(filename))
    lines = _read_lines_with_fallback(resolved)

    upper_lines = [ln.upper() for ln in lines]
    if any("CUST NO." in ln for ln in upper_lines):
        data = _parse_solomon(lines)
    else:
        data = _parse_vrplib(lines)

    data["arquivo_resolvido"] = str(resolved)
    return data


__all__ = ["resolver_arquivo_instancia", "ler_instancia_arquivo"]
