"""Local ESOL aqueous solubility (logS) QSAR predictor with MAPIE v1, Tanimoto OOD & native cache.

Trains strictly from the local MoleculeNet ESOL benchmark
(``data/benchmarks/esol_solubility/delaney-processed.csv``, Delaney 2004, MIT License)
using RDKit physicochemical descriptors + ECFP4 Morgan fingerprints, CatBoostRegressor,
and FormSynth's leakage-free ``MapieConformalPredictor``.

Includes:
- Morgan ECFP4 (radius=2, 2048-bit) Tanimoto applicability-domain detector against the
  ESOL training set (``IN_DOMAIN >= 0.45``, ``BORDERLINE [0.25, 0.45)``,
  ``OUT_OF_DOMAIN < 0.25``).
- Safe, zero-pickle native disk cache stored in ``cache_dir / f"esol_{cache_key[:24]}"``:
  - CatBoost fold models via ``save_model(..., format="cbm")`` / ``load_model(...)``
  - Imputer/scaler parameters and CV+ calibration arrays via ``np.savez(..., allow_pickle=False)``
  - ``manifest.json`` with SHA-256 key, per-file integrity hashes, ``cv_metrics``, and RDKit
    FPS hex strings for training OOD fingerprints.

CRITICAL INVARIANT: Never imports ``torch``, ``torch.cuda``, ``chemprop``, or ``pickle``.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import catboost
import mapie
import numpy as np
import rdkit
from catboost import CatBoostRegressor
from numpy.typing import ArrayLike, NDArray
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
_CACHE_SCHEMA_VERSION = "esol-native-cache-v3"
_MIN_RESIDUAL_SCALE_RATIO = 1e-6
_MIN_RESIDUAL_ABS_FLOOR = 1e-9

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


class _NativeEsolConformalModel:
    """Zero-pickle native CV+ predictor reproducing MAPIE v1 ``CrossConformalRegressor``."""

    def __init__(
        self,
        *,
        alpha: float,
        fold_models: list[CatBoostRegressor],
        imputer_statistics: NDArray[np.float64],
        scaler_mean: NDArray[np.float64],
        scaler_scale: NDArray[np.float64],
        sample_folds: NDArray[np.int64],
        abs_residuals: NDArray[np.float64],
        y_train_std: float,
    ) -> None:
        self.alpha = float(alpha)
        self.fold_models = fold_models
        self.imputer_statistics = np.asarray(imputer_statistics, dtype=np.float64)
        self.scaler_mean = np.asarray(scaler_mean, dtype=np.float64)
        self.scaler_scale = np.asarray(scaler_scale, dtype=np.float64)
        self.sample_folds = np.asarray(sample_folds, dtype=np.int64).reshape(-1)
        self.abs_residuals = np.asarray(abs_residuals, dtype=np.float64).reshape(-1)
        self.y_train_std = float(y_train_std)

    @classmethod
    def from_mapie_conformal(cls, conformal: MapieConformalPredictor) -> _NativeEsolConformalModel:
        """Extract native fold models and calibration arrays from a fitted MAPIE v1 predictor."""
        mapie_wrapper = getattr(conformal, "_mapie_model", None)
        inner_reg = getattr(mapie_wrapper, "_mapie_regressor", None) if mapie_wrapper else None
        if inner_reg is None:
            raise ValueError("Cannot extract native ESOL cache: MAPIE regressor not fitted.")

        ens = getattr(inner_reg, "estimator_", None)
        raw_estimators = list(getattr(ens, "estimators_", []))
        if not raw_estimators:
            raise ValueError("Cannot extract native ESOL cache: no fitted fold estimators.")

        if ens is None:
            raise ValueError("Cannot extract native ESOL cache: estimator_ is missing.")
        k_mat = np.asarray(ens.k_, dtype=np.float64)
        sample_folds = np.nanargmax(k_mat, axis=1).astype(np.int64)
        abs_residuals = np.abs(
            np.asarray(inner_reg.conformity_scores_, dtype=np.float64).reshape(-1)
        )

        cb_models: list[CatBoostRegressor] = []
        imp_stats: list[NDArray[np.float64]] = []
        sc_means: list[NDArray[np.float64]] = []
        sc_scales: list[NDArray[np.float64]] = []

        for est in raw_estimators:
            named = getattr(est, "named_steps", None)
            if not isinstance(named, dict):
                raise ValueError("Expected scikit-learn Pipeline inside ESOL MAPIE folds.")
            imputer = named["imputer"]
            scaler = named["scaler"]
            regressor = named["regressor"]
            if not isinstance(regressor, CatBoostRegressor):
                raise ValueError("Expected CatBoostRegressor inside ESOL MAPIE folds.")

            cb_models.append(regressor)
            imp_stats.append(np.asarray(imputer.statistics_, dtype=np.float64))
            sc_means.append(np.asarray(scaler.mean_, dtype=np.float64))
            raw_scale = np.asarray(scaler.scale_, dtype=np.float64)
            sc_scales.append(np.where(raw_scale > 0.0, raw_scale, 1.0))

        return cls(
            alpha=float(conformal.alpha),
            fold_models=cb_models,
            imputer_statistics=np.vstack(imp_stats),
            scaler_mean=np.vstack(sc_means),
            scaler_scale=np.vstack(sc_scales),
            sample_folds=sample_folds,
            abs_residuals=abs_residuals,
            y_train_std=float(getattr(conformal, "_y_train_std", 0.0)),
        )

    def predict_interval(
        self,
        X_test: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Predict point estimates and MAPIE v1-exact CV+ conformal intervals."""
        x_arr = np.asarray(X_test, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)

        n_folds = len(self.fold_models)
        n_queries = int(x_arr.shape[0])
        fold_preds = np.empty((n_folds, n_queries), dtype=np.float64)

        for fold_idx, cb_model in enumerate(self.fold_models):
            medians = self.imputer_statistics[fold_idx]
            x_imp = np.where(np.isfinite(x_arr), x_arr, medians)
            x_scaled = (x_imp - self.scaler_mean[fold_idx]) / self.scaler_scale[fold_idx]
            fold_preds[fold_idx] = np.asarray(
                cb_model.predict(x_scaled), dtype=np.float64
            ).reshape(-1)

        y_hat = np.mean(fold_preds, axis=0)
        n_cal = int(self.abs_residuals.shape[0])
        sample_preds = fold_preds[self.sample_folds]
        lower_candidates = sample_preds - self.abs_residuals.reshape(-1, 1)
        upper_candidates = sample_preds + self.abs_residuals.reshape(-1, 1)

        conf = 1.0 - self.alpha
        hi_q = min(1.0, conf * (1.0 + 1.0 / n_cal))
        lo_q = max(0.0, 1.0 - hi_q)

        y_low = np.asarray(
            np.quantile(lower_candidates, lo_q, axis=0, method="lower"),
            dtype=np.float64,
        )
        y_high = np.asarray(
            np.quantile(upper_candidates, hi_q, axis=0, method="higher"),
            dtype=np.float64,
        )

        if not (
            np.all(np.isfinite(y_hat))
            and np.all(np.isfinite(y_low))
            and np.all(np.isfinite(y_high))
        ):
            raise RuntimeError("Native ESOL conformal predictor produced non-finite bounds.")

        y_low = np.minimum(y_low, y_hat)
        y_high = np.maximum(y_high, y_hat)

        if self.y_train_std > 0.0:
            min_half_width = max(
                _MIN_RESIDUAL_SCALE_RATIO * self.y_train_std,
                _MIN_RESIDUAL_ABS_FLOOR,
            )
            y_low = np.minimum(y_low, y_hat - min_half_width)
            y_high = np.maximum(y_high, y_hat + min_half_width)

        return y_hat, y_low, y_high


def _atomic_replace_dir(src_dir: Path, dst_dir: Path) -> None:
    """Atomically swap ``src_dir`` into ``dst_dir`` on both POSIX and Windows."""
    backup_dir: Path | None = None
    if dst_dir.exists():
        backup_dir = dst_dir.parent / f".old_{dst_dir.name}_{uuid4().hex[:8]}"
        if dst_dir.is_dir():
            os.replace(dst_dir, backup_dir)
        else:
            dst_dir.unlink(missing_ok=True)
    try:
        os.replace(src_dir, dst_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not dst_dir.exists():
            os.replace(backup_dir, dst_dir)
        raise
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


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
        self._conformal_models: dict[float, _NativeEsolConformalModel] = {}
        self._cv_metrics: dict[float, dict[str, float]] = {}
        self._loaded_from_disk_cache: bool = False

    @property
    def loaded_from_disk_cache(self) -> bool:
        """Whether the most recent ``fit`` call hydrated the model from local native disk cache."""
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
        """Return exact local native cache directory path for the given ``alpha``."""
        cache_key = self.compute_cache_key(alpha=alpha)
        return self.cache_dir / f"esol_{cache_key[:24]}"

    def _try_load_from_disk_cache(self, target_alpha: float) -> bool:
        """Attempt to hydrate native CatBoost/NPZ/JSON ESOL cache with full integrity checks."""
        if not self.use_disk_cache:
            return False
        try:
            expected_key = self.compute_cache_key(alpha=target_alpha)
            bundle_dir = self.cache_dir / f"esol_{expected_key[:24]}"
            manifest_path = bundle_dir / "manifest.json"
            if not bundle_dir.is_dir() or not manifest_path.is_file():
                return False

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                return False
            if (
                manifest.get("schema_version") != _CACHE_SCHEMA_VERSION
                or manifest.get("cache_key") != expected_key
            ):
                return False

            n_folds = int(manifest.get("n_folds", 0))
            n_features = int(manifest.get("n_features", 0))
            if n_folds < 2 or n_features < 1:
                return False

            file_hashes = manifest.get("file_sha256")
            if not isinstance(file_hashes, dict):
                return False

            required_files = ["calibration.npz"] + [f"fold_{i}.cbm" for i in range(n_folds)]
            for rel_name in required_files:
                fpath = bundle_dir / rel_name
                expected_hash = file_hashes.get(rel_name)
                if not fpath.is_file() or not isinstance(expected_hash, str):
                    return False
                if _sha256_file(fpath) != expected_hash:
                    return False

            fp_hex_list = manifest.get("train_ood_fps_hex")
            if not isinstance(fp_hex_list, list) or len(fp_hex_list) < 50:
                return False
            reconstructed_fps = [
                DataStructs.CreateFromFPSText(str(hex_str)) for hex_str in fp_hex_list
            ]
            if any(fp is None for fp in reconstructed_fps):
                return False

            with np.load(bundle_dir / "calibration.npz", allow_pickle=False) as cal:
                imputer_statistics = np.asarray(cal["imputer_statistics"], dtype=np.float64)
                scaler_mean = np.asarray(cal["scaler_mean"], dtype=np.float64)
                scaler_scale = np.asarray(cal["scaler_scale"], dtype=np.float64)
                sample_folds = np.asarray(cal["sample_folds"], dtype=np.int64)
                abs_residuals = np.asarray(cal["abs_residuals"], dtype=np.float64)
                y_train_std = float(np.asarray(cal["y_train_std"], dtype=np.float64).reshape(-1)[0])

            if imputer_statistics.shape != (n_folds, n_features):
                return False
            if scaler_mean.shape != (n_folds, n_features) or scaler_scale.shape != (
                n_folds,
                n_features,
            ):
                return False
            if sample_folds.ndim != 1 or sample_folds.shape != abs_residuals.shape:
                return False
            if int(np.max(sample_folds)) >= n_folds or int(np.min(sample_folds)) < 0:
                return False

            fold_models: list[CatBoostRegressor] = []
            for fold_idx in range(n_folds):
                cb_model = CatBoostRegressor(allow_writing_files=False)
                cb_model.load_model(str(bundle_dir / f"fold_{fold_idx}.cbm"), format="cbm")
                fold_models.append(cb_model)

            native_model = _NativeEsolConformalModel(
                alpha=target_alpha,
                fold_models=fold_models,
                imputer_statistics=imputer_statistics,
                scaler_mean=scaler_mean,
                scaler_scale=scaler_scale,
                sample_folds=sample_folds,
                abs_residuals=abs_residuals,
                y_train_std=y_train_std,
            )

            cached_cv = manifest.get("cv_metrics")
            with self._lock:
                self._conformal_models[target_alpha] = native_model
                self._train_ood_fps = reconstructed_fps
                if isinstance(cached_cv, dict):
                    self._cv_metrics[target_alpha] = {
                        str(k): float(v) for k, v in cached_cv.items()
                    }
                self._loaded_from_disk_cache = True
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load native ESOL disk cache; will retrain cleanly: %s", exc)
            return False

    def _save_to_disk_cache(
        self,
        target_alpha: float,
        native_model: _NativeEsolConformalModel,
        ood_fps: list[Any],
        cv_metrics: dict[str, float] | None = None,
    ) -> None:
        """Atomically persist ESOL fold models (.cbm), calibration (.npz), and manifest.json."""
        if not self.use_disk_cache:
            return
        tmp_dir: Path | None = None
        try:
            cache_key = self.compute_cache_key(alpha=target_alpha)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            final_dir = self.cache_dir / f"esol_{cache_key[:24]}"
            tmp_dir = self.cache_dir / f".tmp_esol_{cache_key[:12]}_{uuid4().hex[:8]}"
            tmp_dir.mkdir(parents=True, exist_ok=False)

            file_hashes: dict[str, str] = {}
            for fold_idx, cb_model in enumerate(native_model.fold_models):
                cbm_name = f"fold_{fold_idx}.cbm"
                cbm_path = tmp_dir / cbm_name
                cb_model.save_model(str(cbm_path), format="cbm")
                file_hashes[cbm_name] = _sha256_file(cbm_path)

            cal_path = tmp_dir / "calibration.npz"
            np.savez(
                cal_path,
                imputer_statistics=native_model.imputer_statistics,
                scaler_mean=native_model.scaler_mean,
                scaler_scale=native_model.scaler_scale,
                sample_folds=native_model.sample_folds,
                abs_residuals=native_model.abs_residuals,
                y_train_std=np.asarray([native_model.y_train_std], dtype=np.float64),
            )
            file_hashes["calibration.npz"] = _sha256_file(cal_path)

            fp_hex_list = [DataStructs.BitVectToFPSText(fp) for fp in ood_fps]
            manifest = {
                "schema_version": _CACHE_SCHEMA_VERSION,
                "cache_key": cache_key,
                "alpha": target_alpha,
                "n_folds": len(native_model.fold_models),
                "n_features": int(native_model.imputer_statistics.shape[1]),
                "file_sha256": file_hashes,
                "train_ood_fps_hex": fp_hex_list,
                "cv_metrics": cv_metrics,
            }
            manifest_path = tmp_dir / "manifest.json"
            with manifest_path.open("w", encoding="utf-8") as handle:
                json.dump(manifest, handle, sort_keys=True, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())

            _atomic_replace_dir(tmp_dir, final_dir)
            tmp_dir = None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Unable to persist ESOL native cache (continuing in-memory): %s", exc)
        finally:
            if tmp_dir is not None and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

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
        """Fit (or hydrate from safe native disk cache) CatBoost + MAPIE CV+ ESOL predictor."""
        target_alpha = round(self.alpha if alpha is None else alpha, 6)
        with self._lock:
            if target_alpha in self._conformal_models:
                return self

        if self._try_load_from_disk_cache(target_alpha):
            return self

        x_all, y_all, inchikeys = self._ensure_dataset_loaded()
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
        conformal.fit(x_all, y_all, groups=inchikeys)
        native_model = _NativeEsolConformalModel.from_mapie_conformal(conformal)
        with self._lock:
            self._conformal_models[target_alpha] = native_model
            self._loaded_from_disk_cache = False
            cached_cv = self._cv_metrics.get(target_alpha)
        self._save_to_disk_cache(target_alpha, native_model, ood_fps, cv_metrics=cached_cv)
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
            conformal.fit(x_all[train_idx], y_all[train_idx], groups=groups[train_idx])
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
                native_fitted = self._conformal_models.get(alpha_key)
                ood_fps = self._train_ood_fps
            if native_fitted is not None and ood_fps is not None:
                self._save_to_disk_cache(
                    alpha_key, native_fitted, ood_fps, cv_metrics=metrics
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
