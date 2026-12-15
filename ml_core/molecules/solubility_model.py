"""Local ESOL aqueous solubility (logS) QSAR predictor with MAPIE v1, Tanimoto OOD & disk cache.

Trains strictly from the local MoleculeNet ESOL benchmark
(``data/benchmarks/esol_solubility/delaney-processed.csv``, Delaney 2004, MIT License)
using RDKit physicochemical descriptors + ECFP4 Morgan fingerprints, CatBoostRegressor,
and FormSynth's leakage-free ``MapieConformalPredictor``.

Includes:
- Morgan ECFP4 (radius=2, 2048-bit) Tanimoto applicability-domain detector against the
  ESOL training set (``IN_DOMAIN >= 0.45``, ``BORDERLINE [0.25, 0.45)``,
  ``OUT_OF_DOMAIN < 0.25``).
- Atomic local disk cache keyed by ESOL CSV SHA-256, hyperparameters, schema version, and
  ``rdkit``/``catboost``/``mapie`` versions with automatic recovery on corrupted cache files.

CRITICAL INVARIANT: Never imports ``torch``, ``torch.cuda``, or ``chemprop`` at module load time.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import logging
import os
import pickle
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import catboost
import mapie
import numpy as np
import rdkit
from catboost import CatBoostRegressor
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_core.formulation.conformal import MapieConformalPredictor
from ml_core.molecules._rdkit_loader import Chem, DataStructs, RDKitMol
from ml_core.molecules.cheminformatics import (
    compute_ml_descriptor_vector,
    compute_morgan_fingerprint,
    compute_morgan_numpy,
)
from ml_core.schemas.molecules import ConformalInterval, EsolOODStatus

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ESOL_CSV_PATH: Path = (
    _REPO_ROOT / "data" / "benchmarks" / "esol_solubility" / "delaney-processed.csv"
)
_DEFAULT_FALLBACK_CACHE_DIR: Path = _REPO_ROOT / "ml_core" / ".cache" / "esol"

_MORGAN_RADIUS = 2
_MORGAN_BITS = 256
_OOD_MORGAN_RADIUS = 2
_OOD_MORGAN_BITS = 2048
_OOD_IN_DOMAIN_THRESHOLD = 0.45
_OOD_BORDERLINE_THRESHOLD = 0.25
_CACHE_SCHEMA_VERSION = "esol-disk-cache-v1"

_CACHE_LOCK = threading.Lock()
_PREDICTOR_CACHE: dict[tuple[str, float, str], EsolSolubilityPredictor] = {}


def classify_esol_ood_status(max_tanimoto_esol: float) -> EsolOODStatus:
    """Classify ESOL applicability domain from maximum ECFP4 Tanimoto similarity."""
    if max_tanimoto_esol >= _OOD_IN_DOMAIN_THRESHOLD:
        return EsolOODStatus.IN_DOMAIN
    if max_tanimoto_esol >= _OOD_BORDERLINE_THRESHOLD:
        return EsolOODStatus.BORDERLINE
    return EsolOODStatus.OUT_OF_DOMAIN


def resolve_esol_cache_dir(explicit_dir: Path | None = None) -> Path:
    """Resolve local disk cache directory (``STORAGE_DIR/model_cache/esol`` or fallback)."""
    if explicit_dir is not None:
        return explicit_dir.resolve()
    storage_env = (os.environ.get("STORAGE_DIR") or "").strip()
    if storage_env:
        return (Path(storage_env) / "model_cache" / "esol").resolve()
    return _DEFAULT_FALLBACK_CACHE_DIR.resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _featurize_mol(mol: RDKitMol) -> NDArray[np.float64]:
    """Compute concatenated [12 RDKit physicochemical descriptors, 256-bit ECFP4] feature row."""
    desc = compute_ml_descriptor_vector(mol)
    fp = compute_morgan_numpy(mol, radius=_MORGAN_RADIUS, n_bits=_MORGAN_BITS)
    return np.concatenate([desc, fp])


def _load_esol_dataset(
    csv_path: Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.str_], list[Any]]:
    """Load and featurize MoleculeNet ESOL CSV strictly from a local file path.

    Returns ``(X, y, inchikeys, ood_ecfp4_fps)`` so cross-validation can group identical
    molecules by ``InChIKey`` and Tanimoto OOD can score query molecules against the
    2048-bit ECFP4 fingerprints of the ESOL training corpus.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Local ESOL solubility benchmark CSV not found at '{csv_path}'. "
            "Air-gapped runtime requires local benchmark files under data/benchmarks/."
        )

    features: list[NDArray[np.float64]] = []
    targets: list[float] = []
    inchikeys: list[str] = []
    ood_fps: list[Any] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_smiles = (row.get("smiles") or "").strip()
            raw_target = (row.get("measured log solubility in mols per litre") or "").strip()
            if not raw_smiles or not raw_target:
                continue
            mol = Chem.MolFromSmiles(raw_smiles)
            if mol is None:
                continue
            ik = str(Chem.MolToInchiKey(mol)) or str(Chem.MolToSmiles(mol, canonical=True))
            features.append(_featurize_mol(mol))
            targets.append(float(raw_target))
            inchikeys.append(ik)
            ood_fps.append(
                compute_morgan_fingerprint(
                    mol,
                    radius=_OOD_MORGAN_RADIUS,
                    n_bits=_OOD_MORGAN_BITS,
                )
            )

    if len(features) < 50:
        raise ValueError(
            f"ESOL dataset at '{csv_path}' contains too few valid molecules ({len(features)})."
        )

    return (
        np.vstack(features).astype(np.float64),
        np.asarray(targets, dtype=np.float64),
        np.asarray(inchikeys, dtype=np.str_),
        ood_fps,
    )


def _build_esol_pipeline(*, random_seed: int = 42, iterations: int = 250) -> Pipeline:
    """Build leakage-free scikit-learn pipeline (Imputer + Scaler + CatBoostRegressor)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "regressor",
                CatBoostRegressor(
                    iterations=iterations,
                    depth=5,
                    learning_rate=0.07,
                    l2_leaf_reg=3.0,
                    random_seed=random_seed,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=-1,
                ),
            ),
        ]
    )


def is_chemprop_available() -> bool:
    """Capability probe checking whether Chemprop v2 + PyTorch are installed (no imports)."""
    return (
        importlib.util.find_spec("chemprop") is not None
        and importlib.util.find_spec("torch") is not None
    )


class EsolSolubilityPredictor:
    """Local CatBoost + MAPIE v1 conformal aqueous solubility (logS, mol/L) predictor."""

    def __init__(
        self,
        *,
        csv_path: Path | None = None,
        alpha: float = 0.10,
        random_seed: int = 42,
        mapie_cv: int = 3,
        iterations: int = 250,
        cache_dir: Path | None = None,
        use_disk_cache: bool = True,
    ) -> None:
        if not (0.0 < alpha < 0.5):
            raise ValueError(f"alpha must lie strictly in (0, 0.5), got {alpha}.")
        self.csv_path = (csv_path if csv_path is not None else DEFAULT_ESOL_CSV_PATH).resolve()
        self.alpha = alpha
        self.random_seed = random_seed
        self.mapie_cv = mapie_cv
        self.iterations = iterations
        self.cache_dir = resolve_esol_cache_dir(cache_dir)
        self.use_disk_cache = use_disk_cache

        self._lock = threading.Lock()
        self._X: NDArray[np.float64] | None = None
        self._y: NDArray[np.float64] | None = None
        self._inchikeys: NDArray[np.str_] | None = None
        self._train_ood_fps: list[Any] | None = None
        self._conformal_models: dict[float, MapieConformalPredictor] = {}
        self._cv_metrics: dict[float, dict[str, float]] = {}
        self._loaded_from_disk_cache: bool = False

    @property
    def loaded_from_disk_cache(self) -> bool:
        """Whether the most recent ``fit`` call hydrated the model from local disk cache."""
        return self._loaded_from_disk_cache

    @property
    def cv_r2(self) -> float | None:
        """Cached 5-fold GroupKFold CV R2 score for default ``alpha`` (if evaluated)."""
        with self._lock:
            default_key = round(self.alpha, 6)
            if default_key in self._cv_metrics:
                return self._cv_metrics[default_key].get("r2")
            if self._cv_metrics:
                latest_metrics = next(reversed(self._cv_metrics.values()))
                return latest_metrics.get("r2")
            return None

    def get_cv_r2(self, alpha: float | None = None) -> float | None:
        """Return cached 5-fold GroupKFold CV R2 for a specific ``alpha`` if available."""
        key = round(self.alpha if alpha is None else alpha, 6)
        with self._lock:
            metrics = self._cv_metrics.get(key)
            return metrics.get("r2") if metrics is not None else None

    def compute_cache_key(self, alpha: float | None = None) -> str:
        """Compute deterministic SHA-256 disk-cache key from data, params, and library versions."""
        target_alpha = round(self.alpha if alpha is None else alpha, 6)
        csv_sha = _sha256_file(self.csv_path)
        manifest = {
            "schema_version": _CACHE_SCHEMA_VERSION,
            "csv_sha256": csv_sha,
            "alpha": target_alpha,
            "random_seed": self.random_seed,
            "iterations": self.iterations,
            "mapie_cv": self.mapie_cv,
            "morgan_radius": _MORGAN_RADIUS,
            "morgan_bits": _MORGAN_BITS,
            "ood_morgan_radius": _OOD_MORGAN_RADIUS,
            "ood_morgan_bits": _OOD_MORGAN_BITS,
            "rdkit_version": str(getattr(rdkit, "__version__", "unknown")),
            "catboost_version": str(getattr(catboost, "__version__", "unknown")),
            "mapie_version": str(getattr(mapie, "__version__", "unknown")),
        }
        canonical_json = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    def cache_path(self, alpha: float | None = None) -> Path:
        """Return exact local cache file path for the given ``alpha``."""
        cache_key = self.compute_cache_key(alpha=alpha)
        return self.cache_dir / f"esol_{cache_key[:24]}.pkl"

    def _try_load_from_disk_cache(self, target_alpha: float) -> bool:
        """Attempt to hydrate fitted conformal model & ECFP4 OOD fingerprints from disk cache."""
        if not self.use_disk_cache:
            return False
        try:
            expected_key = self.compute_cache_key(alpha=target_alpha)
            path = self.cache_dir / f"esol_{expected_key[:24]}.pkl"
            if not path.is_file():
                return False
            with path.open("rb") as handle:
                payload = pickle.load(handle)  # noqa: S301
            if not isinstance(payload, dict):
                return False
            if (
                payload.get("schema_version") != _CACHE_SCHEMA_VERSION
                or payload.get("cache_key") != expected_key
            ):
                return False
            conformal = payload.get("conformal_model")
            fp_hex_list = payload.get("train_ood_fps_hex")
            if not isinstance(conformal, MapieConformalPredictor) or not getattr(
                conformal, "_is_fitted", False
            ):
                return False
            if not isinstance(fp_hex_list, list) or len(fp_hex_list) < 50:
                return False
            reconstructed_fps = [
                DataStructs.CreateFromFPSText(str(hex_str)) for hex_str in fp_hex_list
            ]
            if any(fp is None for fp in reconstructed_fps):
                return False

            cached_cv = payload.get("cv_metrics")
            with self._lock:
                self._conformal_models[target_alpha] = conformal
                self._train_ood_fps = reconstructed_fps
                if isinstance(cached_cv, dict):
                    self._cv_metrics[target_alpha] = {
                        str(k): float(v) for k, v in cached_cv.items()
                    }
                self._loaded_from_disk_cache = True
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load ESOL disk cache; will retrain cleanly: %s", exc)
            return False

    def _save_to_disk_cache(
        self,
        target_alpha: float,
        conformal: MapieConformalPredictor,
        ood_fps: list[Any],
        cv_metrics: dict[str, float] | None = None,
    ) -> None:
        """Atomically persist fitted conformal model & ECFP4 OOD corpus (tmp + os.replace)."""
        if not self.use_disk_cache:
            return
        try:
            cache_key = self.compute_cache_key(alpha=target_alpha)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            final_path = self.cache_dir / f"esol_{cache_key[:24]}.pkl"
            fp_hex_list = [DataStructs.BitVectToFPSText(fp) for fp in ood_fps]
            payload = {
                "schema_version": _CACHE_SCHEMA_VERSION,
                "cache_key": cache_key,
                "conformal_model": conformal,
                "train_ood_fps_hex": fp_hex_list,
                "cv_metrics": cv_metrics,
            }
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".esol_{cache_key[:12]}_",
                suffix=".tmp",
                dir=str(self.cache_dir),
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_path, final_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Unable to persist ESOL disk cache (continuing in-memory): %s", exc)

    def _ensure_dataset_loaded(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.str_]]:
        with self._lock:
            if (
                self._X is None
                or self._y is None
                or self._inchikeys is None
                or self._train_ood_fps is None
            ):
                x_all, y_all, iks, fps = _load_esol_dataset(self.csv_path)
                self._X = x_all
                self._y = y_all
                self._inchikeys = iks
                self._train_ood_fps = fps
            return self._X, self._y, self._inchikeys

    def _ensure_ood_fps_loaded(self) -> list[Any]:
        with self._lock:
            if self._train_ood_fps is not None:
                return self._train_ood_fps
        self._ensure_dataset_loaded()
        with self._lock:
            assert self._train_ood_fps is not None
            return self._train_ood_fps

    def fit(self, *, alpha: float | None = None) -> EsolSolubilityPredictor:
        """Fit (or hydrate from atomic disk cache) CatBoost + MAPIE CV+ ESOL predictor."""
        target_alpha = round(self.alpha if alpha is None else alpha, 6)
        with self._lock:
            if target_alpha in self._conformal_models:
                return self

        if self._try_load_from_disk_cache(target_alpha):
            return self

        x_all, y_all, _ = self._ensure_dataset_loaded()
        ood_fps = self._ensure_ood_fps_loaded()
        pipeline = _build_esol_pipeline(
            random_seed=self.random_seed,
            iterations=self.iterations,
        )
        conformal = MapieConformalPredictor(
            pipeline,
            alpha=target_alpha,
            cv=self.mapie_cv,
            random_state=self.random_seed,
        )
        conformal.fit(x_all, y_all)
        with self._lock:
            self._conformal_models[target_alpha] = conformal
            self._loaded_from_disk_cache = False
            cached_cv = self._cv_metrics.get(target_alpha)
        self._save_to_disk_cache(target_alpha, conformal, ood_fps, cv_metrics=cached_cv)
        return self

    def evaluate_5fold_cv(
        self,
        alpha: float = 0.10,
        *,
        y_override: NDArray[np.float64] | None = None,
    ) -> dict[str, float]:
        """Run strict leakage-free 5-fold InChIKey-grouped CV on local ESOL molecules.

        Uses ``GroupKFold(n_splits=5)`` grouped by ``InChIKey`` so identical molecules
        (duplicate InChIKeys in ``delaney-processed.csv``) NEVER leak between train and
        test folds. Every preprocessing step (imputer, scaler), CatBoost model, and MAPIE
        conformal calibrator is fitted strictly inside each training fold.
        """
        if not (0.0 < alpha < 0.5):
            raise ValueError(f"alpha must lie strictly in (0, 0.5), got {alpha}.")

        alpha_key = round(alpha, 6)
        x_all, y_loaded, groups = self._ensure_dataset_loaded()
        if y_override is not None:
            y_all = np.asarray(y_override, dtype=np.float64).reshape(-1)
            if y_all.shape[0] != x_all.shape[0]:
                raise ValueError(
                    f"y_override length ({y_all.shape[0]}) must match "
                    f"dataset rows ({x_all.shape[0]})."
                )
        else:
            y_all = y_loaded

        n_samples = int(y_all.shape[0])
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=self.random_seed)

        oof_hat = np.empty(n_samples, dtype=np.float64)
        oof_low = np.empty(n_samples, dtype=np.float64)
        oof_high = np.empty(n_samples, dtype=np.float64)

        for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(x_all, y_all, groups=groups)):
            pipeline = _build_esol_pipeline(
                random_seed=self.random_seed + fold_idx,
                iterations=self.iterations,
            )
            conformal = MapieConformalPredictor(
                pipeline,
                alpha=alpha,
                cv=self.mapie_cv,
                random_state=self.random_seed + fold_idx,
            )
            conformal.fit(x_all[train_idx], y_all[train_idx])
            y_hat, y_low, y_high = conformal.predict_interval(x_all[test_idx])
            oof_hat[test_idx] = y_hat
            oof_low[test_idx] = y_low
            oof_high[test_idx] = y_high

        metrics = {
            "r2": round(float(r2_score(y_all, oof_hat)), 4),
            "mae": round(float(mean_absolute_error(y_all, oof_hat)), 4),
            "rmse": round(float(root_mean_squared_error(y_all, oof_hat)), 4),
            "picp": round(float(np.mean((y_all >= oof_low) & (y_all <= oof_high))), 4),
            "n_evaluated": float(n_samples),
            "n_unique_inchikeys": float(len(set(groups.tolist()))),
        }
        if y_override is None:
            with self._lock:
                self._cv_metrics[alpha_key] = metrics
                conformal_fitted = self._conformal_models.get(alpha_key)
                ood_fps = self._train_ood_fps
            if conformal_fitted is not None and ood_fps is not None:
                self._save_to_disk_cache(
                    alpha_key, conformal_fitted, ood_fps, cv_metrics=metrics
                )
        return metrics

    def score_ood_batch(
        self,
        mols: Sequence[RDKitMol],
    ) -> list[tuple[float, EsolOODStatus]]:
        """Compute ``(max_tanimoto_esol, esol_ood_status)`` against ESOL 2048-bit ECFP4 corpus."""
        if not mols:
            return []
        train_fps = self._ensure_ood_fps_loaded()
        results: list[tuple[float, EsolOODStatus]] = []
        for mol in mols:
            q_fp = compute_morgan_fingerprint(
                mol,
                radius=_OOD_MORGAN_RADIUS,
                n_bits=_OOD_MORGAN_BITS,
            )
            sims = DataStructs.BulkTanimotoSimilarity(q_fp, train_fps)
            max_sim = round(float(min(1.0, max(0.0, max(sims) if sims else 0.0))), 4)
            results.append((max_sim, classify_esol_ood_status(max_sim)))
        return results

    def score_ood(self, mol: RDKitMol) -> tuple[float, EsolOODStatus]:
        """Compute ``(max_tanimoto_esol, esol_ood_status)`` for a single RDKit molecule."""
        return self.score_ood_batch([mol])[0]

    def predict_intervals_batch(
        self,
        mols: Sequence[RDKitMol],
        *,
        alpha: float | None = None,
    ) -> list[ConformalInterval]:
        """Predict vectorized conformal logS intervals for a batch of RDKit molecules."""
        if not mols:
            return []

        target_alpha = round(self.alpha if alpha is None else alpha, 6)
        with self._lock:
            conformal = self._conformal_models.get(target_alpha)
        if conformal is None:
            self.fit(alpha=target_alpha)
            with self._lock:
                conformal = self._conformal_models[target_alpha]

        x_query = np.vstack([_featurize_mol(mol) for mol in mols]).astype(np.float64)
        y_hat, y_low, y_high = conformal.predict_interval(x_query)

        intervals: list[ConformalInterval] = []
        for idx in range(len(mols)):
            hat_val = round(float(y_hat[idx]), 4)
            low_val = round(float(min(y_low[idx], hat_val)), 4)
            high_val = round(float(max(y_high[idx], hat_val)), 4)
            intervals.append(
                ConformalInterval(
                    y_hat=hat_val,
                    y_low=low_val,
                    y_high=high_val,
                    alpha=target_alpha,
                )
            )
        return intervals

    def predict_interval(
        self,
        mol: RDKitMol,
        *,
        alpha: float | None = None,
    ) -> ConformalInterval:
        """Predict a single conformal logS interval for an RDKit molecule."""
        return self.predict_intervals_batch([mol], alpha=alpha)[0]

    def predict_with_ood_batch(
        self,
        mols: Sequence[RDKitMol],
        *,
        alpha: float | None = None,
    ) -> list[tuple[ConformalInterval, float, EsolOODStatus]]:
        """Predict conformal logS intervals paired with ESOL Tanimoto OOD status."""
        if not mols:
            return []
        intervals = self.predict_intervals_batch(mols, alpha=alpha)
        ood_scores = self.score_ood_batch(mols)
        return [
            (iv, max_sim, status)
            for iv, (max_sim, status) in zip(intervals, ood_scores, strict=True)
        ]


def get_esol_predictor(
    *,
    alpha: float = 0.10,
    csv_path: Path | None = None,
    cache_dir: Path | None = None,
    use_disk_cache: bool = True,
) -> EsolSolubilityPredictor:
    """Return a cached, fitted ``EsolSolubilityPredictor`` singleton for instant repeated calls."""
    resolved_path = (csv_path if csv_path is not None else DEFAULT_ESOL_CSV_PATH).resolve()
    resolved_cache = resolve_esol_cache_dir(cache_dir)
    cache_key_dir = str(resolved_cache) if use_disk_cache else "nocache"
    key = (str(resolved_path), round(alpha, 6), cache_key_dir)
    with _CACHE_LOCK:
        predictor = _PREDICTOR_CACHE.get(key)
        if predictor is None:
            predictor = EsolSolubilityPredictor(
                csv_path=resolved_path,
                alpha=alpha,
                cache_dir=resolved_cache,
                use_disk_cache=use_disk_cache,
            )
            predictor.fit(alpha=alpha)
            _PREDICTOR_CACHE[key] = predictor
        return predictor
