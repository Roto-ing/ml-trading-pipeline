# Este archivo: guarda una foto (hashes) del codigo, datos y reportes antes de cambiar algo.
"""Fase 0: congela la evidencia antes de tocar nada (código, datos, configuración, reportes, artefactos, entorno).

``python -m ml_trading_pipeline.evidence_snapshot [--label texto]`` escribe ``reports/snapshots/<id>/SNAPSHOT.json``.
Es determinista: dos snapshots del mismo estado producen el mismo ``tree_sha256`` por sección, de modo que un cambio
posterior (código, datos, holdout) se detecta comparando con :func:`diff_snapshots`.

Declara además las dos rutas del proyecto, que **no se mezclan**:

* ``legacy``: ``pipeline.py``, ``walkforward.py``, ``FeatureEngineer``, ``ModelArtifact`` y ``live.py``.
* ``alpha``: ``alpha_data.py``, ``alpha_features.py``, ``alpha_research.py`` y su predictor propio.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_DIR = PROJECT_ROOT / "reports" / "snapshots"

ROUTES = {
    "legacy": {
        "modules": ["pipeline.py", "walkforward.py", "features.py (FeatureEngineer)", "artifacts.py (ModelArtifact)", "live.py",
                    "targets.py (generate_primary_sides)", "backtest.py", "paper.py", "thresholding.py", "strategy_validation.py"],
        "predictor": "ModelArtifact (sklearn + scaler + FeatureEngineer) servido por live.py",
        "note": "Única ruta con servicio live/paper. Sus resultados y los de alpha NO son del mismo modelo.",
    },
    "alpha": {
        "modules": ["alpha_data.py", "alpha_features.py", "alpha_research.py (Predictor/Platt propios)", "signal_audit.py",
                    "multiple_testing.py", "macro.py", "alpha_report.py"],
        "predictor": "alpha_research.Predictor (logreg/HGB/ET/regresor/meta) con calibración Platt propia",
        "note": "Motor de investigación a nivel de barra. No tiene adaptador live hasta que exista un candidato VALIDATED.",
    },
}

PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "numba", "joblib", "statsmodels", "streamlit", "plotly",
            "pyspark", "MetaTrader5", "matplotlib", "pytest")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tree(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(files):
        h.update(f"{k}:{files[k]}\n".encode())
    return h.hexdigest()


def _hash_glob(root: Path, patterns: tuple[str, ...], exclude: tuple[str, ...] = ("__pycache__", ".pyc")) -> dict[str, str]:
    out: dict[str, str] = {}
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if p.is_file() and not any(e in str(p) for e in exclude):
                out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


def _config() -> dict[str, Any]:
    from .config import PipelineConfig

    return json.loads(json.dumps(dataclasses.asdict(PipelineConfig()), default=str))


def _environment() -> dict[str, Any]:
    pk = {}
    for name in PACKAGES:
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pk[name] = None
    return {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(), "packages": pk}


def _holdout_seal(root: Path) -> dict[str, Any]:
    """Huella del bloque sellado: hash de las filas ≥ corte. Si cambia, alguien tocó el holdout."""
    from .alpha_data import DEV_FRACTION, PRIMARY_FILE
    from .data_sources import RAW_DIR, load_utc

    data = load_utc(RAW_DIR / PRIMARY_FILE)
    hold_start = int(len(data) * DEV_FRACTION)
    block = data.iloc[hold_start:]
    digest = hashlib.sha256(pd.util.hash_pandas_object(block, index=True).to_numpy().tobytes()).hexdigest()
    looks = None
    latest = root / "reports" / "ALPHA_LATEST.json"
    if latest.exists():
        looks = json.loads((root / "reports" / "alpha" / json.loads(latest.read_text(encoding="utf-8"))["run_id"] / "summary.json")
                           .read_text(encoding="utf-8")).get("holdout_looks_total")
    return {"hold_start_index": hold_start, "hold_start_time": str(data.index[hold_start]), "rows": int(len(block)),
            "block_sha256": digest, "holdout_looks_recorded": looks}


def take_snapshot(label: str = "", out_dir: Path | None = None, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    code = _hash_glob(root, ("src/**/*.py", "scripts/*.py", "tests/*.py", "frontend/**/*.py"))
    data = _hash_glob(root, ("data/raw/*",), exclude=(".gitkeep",))
    reports = _hash_glob(root, ("reports/*.json", "reports/alpha/registry.jsonl", "reports/alpha/20*/summary.json",
                                "reports/alpha/20*/registry.csv", "reports/alpha/20*/PREREGISTRATION.json",
                                "reports/experiments/2*/summary.json", "reports/edge/2*/summary.json"))
    artifacts = _hash_glob(root, ("artifacts/**/*",))
    snap: dict[str, Any] = {
        "label": label,
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "routes": ROUTES,
        "sections": {"code": {"files": code, "tree_sha256": _tree(code)}, "data": {"files": data, "tree_sha256": _tree(data)},
                     "reports": {"files": reports, "tree_sha256": _tree(reports)},
                     "artifacts": {"files": artifacts, "tree_sha256": _tree(artifacts)}},
        "config_defaults": _config(),
        "environment": _environment(),
        "holdout_seal": _holdout_seal(root),
        "policy": "El holdout permanece sellado: ninguna fase de auditoría/búsqueda posterior puede leerlo para decidir.",
    }
    snap["snapshot_id"] = hashlib.sha256(json.dumps({k: v["tree_sha256"] for k, v in snap["sections"].items()}, sort_keys=True).encode()).hexdigest()[:16]
    out = (out_dir or SNAPSHOT_DIR) / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    (out / "SNAPSHOT.json").write_text(json.dumps(snap, indent=1, ensure_ascii=False), encoding="utf-8")
    snap["path"] = str(out)
    return snap


def diff_snapshots(a: dict[str, Any], b: dict[str, Any]) -> dict[str, dict[str, list[str]]]:
    """Archivos añadidos / eliminados / modificados por sección entre dos snapshots."""
    out: dict[str, dict[str, list[str]]] = {}
    for sec in a["sections"]:
        fa, fb = a["sections"][sec]["files"], b["sections"][sec]["files"]
        out[sec] = {"added": sorted(set(fb) - set(fa)), "removed": sorted(set(fa) - set(fb)),
                    "modified": sorted(k for k in set(fa) & set(fb) if fa[k] != fb[k])}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    s = take_snapshot(a.label)
    print(json.dumps({"snapshot_id": s["snapshot_id"], "path": s["path"], "holdout": s["holdout_seal"],
                      "sections": {k: {"files": len(v["files"]), "tree": v["tree_sha256"][:12]} for k, v in s["sections"].items()}},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
