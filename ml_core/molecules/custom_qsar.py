"""Project-specific Custom CSV QSAR predictor with GroupKFold CV, MAPIE v1 & zero-pickle bundles.

Allows chemists to upload an arbitrary local CSV table of ``(SMILES, target_property)``
measurements (e.g., boiling point, Tg, refractive index, viscosity, logP) and train a
leakage-free CatBoost + MAPIE v1 conformal QSAR model with 5-fold ``InChIKey GroupKFold``
validation, 2048-bit ECFP4 Tanimoto applicability-domain detection, and safe native
disk persistence (``.cbm`` + ``calibration.npz(allow_pickle=False)`` + ``manifest.json``
with SHA-256 integrity verification).

CRITICAL INVARIANT: Never imports ``torch``, ``torch.cuda``, ``chemprop``, or ``pickle``.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import shutil
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from catboost import CatBoostRegressor
from numpy.typing import NDArray
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from ml_core.formulation.conformal import MapieConformalPredictor
from ml_core.molecules._rdkit_loader import Chem, DataStructs, RDKitMol
from ml_core.molecules.cheminformatics import compute_morgan_fingerprint
from ml_core.molecules.solubility_model import (
    _OOD_MORGAN_BITS,
    _OOD_MORGAN_RADIUS,
    _atomic_replace_dir,
    _build_esol_pipeline,
    _featurize_mol,
    _NativeEsolConformalModel,
    _sha256_file,
    classify_esol_ood_status,
)
from ml_core.schemas.molecules import (
    ConformalInterval,
    CustomQsarModelMetadata,
    CustomQsarPrediction,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_FALLBACK_QSAR_DIR: Path = _REPO_ROOT / "ml_core" / ".cache" / "custom_qsar"
_CUSTOM_QSAR_SCHEMA_VERSION = "custom-qsar-native-v1"
_AUTO_SMILES_CANDIDATES: tuple[str, ...] = (
    "smiles",
    "canonical_smiles",
    "smi",
    "structure",
    "mol_smiles",
)
_MIN_VALID_ROWS = 15
_MIN_UNIQUE_INCHIKEYS = 5
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_BUNDLE_CACHE_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[tuple[str, int], CustomMolecularQsarPredictor] = {}


def _sanitize_path_segment(value: str, label: str) -> str:
    cleaned = value.strip()
    if not cleaned or cleaned in {".", ".."} or not _SAFE_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid {label} '{value}': must match {_SAFE_ID_RE.pattern} without path separators."
        )
    return cleaned


def resolve_custom_qsar_dir(project_id: str, storage_dir: Path | None = None) -> Path:
    """Resolve local bundle root ``STORAGE_DIR/model_cache/custom_qsar/<project_id>``."""
    safe_project = _sanitize_path_segment(project_id, "project_id")
    if storage_dir is not None:
        return (storage_dir / "model_cache" / "custom_qsar" / safe_project).resolve()
    storage_env = (os.environ.get("STORAGE_DIR") or "").strip()
    if storage_env:
        return (Path(storage_env) / "model_cache" / "custom_qsar" / safe_project).resolve()
    return (_DEFAULT_FALLBACK_QSAR_DIR / safe_project).resolve()


def _decode_csv_bytes(csv_bytes: bytes) -> str:
    """Decode CSV payload trying UTF-8 (with optional BOM) first, then cp1251."""
    if not csv_bytes or not csv_bytes.strip():
        raise ValueError("CSV payload is empty.")
    try:
        return csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return csv_bytes.decode("cp1251")
        except UnicodeDecodeError as exc:
            raise ValueError("Unable to decode CSV bytes as UTF-8 or cp1251.") from exc


def _detect_csv_delimiter(text: str) -> str:
    """Auto-detect CSV delimiter among ``,``, ``;``, and ``\\t``."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("CSV payload contains no non-empty lines.")

    header_line = lines[0]
    sample = "\n".join(lines[:10])

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        delim = dialect.delimiter
        if delim in {",", ";", "\t"} and len(next(csv.reader([header_line], delimiter=delim))) >= 2:
            return delim
    except csv.Error:
        pass

    best_delim = ","
    best_cols = 0
    for candidate in (",", ";", "\t"):
        n_cols = len(next(csv.reader([header_line], delimiter=candidate)))
        if n_cols > best_cols:
            best_cols = n_cols
            best_delim = candidate
    return best_delim


def _resolve_column_name(
    headers: Sequence[str],
    requested: str | None,
    *,
    auto_candidates: Sequence[str] = (),
    role: str,
) -> tuple[str, str]:
    """Resolve ``(raw_header_key, stripped_display_name)`` from CSV header names."""
    stripped_to_raw: dict[str, str] = {}
    lower_to_raw: dict[str, str] = {}
    for raw_h in headers:
        if raw_h is None:
            continue
        clean_h = raw_h.strip()
        if not clean_h:
            continue
        stripped_to_raw.setdefault(clean_h, raw_h)
        lower_to_raw.setdefault(clean_h.lower(), raw_h)

    if requested is not None:
        req_clean = requested.strip()
        if not req_clean:
            raise ValueError(f"{role} column name must not be empty.")
        if req_clean in stripped_to_raw:
            return stripped_to_raw[req_clean], req_clean
        if req_clean.lower() in lower_to_raw:
            raw_match = lower_to_raw[req_clean.lower()]
            return raw_match, raw_match.strip()
        raise ValueError(
            f"{role} column '{requested}' not found in CSV headers "
            f"(available: {list(stripped_to_raw.keys())})."
        )

    for candidate in auto_candidates:
        if candidate in lower_to_raw:
            raw_match = lower_to_raw[candidate]
            return raw_match, raw_match.strip()

    raise ValueError(
        f"Unable to auto-detect {role} column from CSV headers "
        f"(available: {list(stripped_to_raw.keys())}; expected one of {list(auto_candidates)})."
    )


def _parse_float_value(raw: str, *, delimiter: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    if delimiter != "," and "," in cleaned and "." not in cleaned:
        cleaned = cleaned.replace(",", ".")
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


class CustomMolecularQsarPredictor:
    """Project-specific CatBoost + MAPIE v1 QSAR predictor with native zero-pickle persistence."""

    def __init__(
        self,
        *,
        metadata: CustomQsarModelMetadata,
        native_model: _NativeEsolConformalModel,
        train_ood_fps: list[Any],
    ) -> None:
        self.metadata = metadata
        self._native_model = native_model
        self._train_ood_fps = train_ood_fps

    @classmethod
    def train_from_csv(
        cls,
        csv_bytes: bytes,
        *,
        target_column: str,
        property_name: str,
        unit: str | None = None,
        smiles_column: str | None = None,
        alpha: float = 0.10,
        random_seed: int = 42,
        mapie_cv: int = 3,
        iterations: int = 220,
        model_id: str | None = None,
    ) -> CustomMolecularQsarPredictor:
        """Train and 5-fold GroupKFold-validate a custom QSAR model from raw CSV bytes."""
        if not (0.0 < alpha < 0.5):
            raise ValueError(f"alpha must lie strictly in (0, 0.5), got {alpha}.")
        prop_clean = property_name.strip()
        if not prop_clean:
            raise ValueError("property_name must not be empty.")
        if mapie_cv < 2:
            raise ValueError(f"mapie_cv must be >= 2, got {mapie_cv}.")

        text = _decode_csv_bytes(csv_bytes)
        delimiter = _detect_csv_delimiter(text)
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError("CSV payload has no header row.")

        raw_smiles_key, resolved_smiles_col = _resolve_column_name(
            reader.fieldnames,
            smiles_column,
            auto_candidates=_AUTO_SMILES_CANDIDATES,
            role="SMILES",
        )
        raw_target_key, resolved_target_col = _resolve_column_name(
            reader.fieldnames,
            target_column,
            role="Target",
        )

        features: list[NDArray[np.float64]] = []
        targets: list[float] = []
        inchikeys: list[str] = []
        ood_fps: list[Any] = []

        for row in reader:
            raw_smi = (row.get(raw_smiles_key) or "").strip()
            raw_tgt = (row.get(raw_target_key) or "").strip()
            if not raw_smi or not raw_tgt:
                continue
            y_val = _parse_float_value(raw_tgt, delimiter=delimiter)
            if y_val is None:
                continue
            mol = Chem.MolFromSmiles(raw_smi)
            if mol is None:
                continue
            ik = str(Chem.MolToInchiKey(mol)) or str(Chem.MolToSmiles(mol, canonical=True))
            features.append(_featurize_mol(mol))
            targets.append(y_val)
            inchikeys.append(ik)
            ood_fps.append(
                compute_morgan_fingerprint(
                    mol,
                    radius=_OOD_MORGAN_RADIUS,
                    n_bits=_OOD_MORGAN_BITS,
                )
            )

        n_samples = len(features)
        min_required = max(
            _MIN_VALID_ROWS,
            math.ceil(max(1.0 / alpha, 1.0 / (1.0 - alpha))),
        )
        if n_samples < min_required:
            raise ValueError(
                f"Custom QSAR training requires at least {min_required} valid molecule rows "
                f"(got {n_samples})."
            )

        n_unique_iks = len(set(inchikeys))
        if n_unique_iks < _MIN_UNIQUE_INCHIKEYS:
            raise ValueError(
                f"Custom QSAR training requires at least {_MIN_UNIQUE_INCHIKEYS} unique InChIKey "
                f"groups for 5-fold GroupKFold CV (got {n_unique_iks})."
            )

        x_all = np.vstack(features).astype(np.float64)
        y_all = np.asarray(targets, dtype=np.float64)
        groups = np.asarray(inchikeys, dtype=np.str_)

        # Strict leakage-free 5-fold GroupKFold grouped by InChIKey.
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=random_seed)
        oof_hat = np.empty(n_samples, dtype=np.float64)
        oof_low = np.empty(n_samples, dtype=np.float64)
        oof_high = np.empty(n_samples, dtype=np.float64)

        for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(x_all, y_all, groups=groups)):
            cv_pipe = _build_esol_pipeline(
                random_seed=random_seed + fold_idx,
                iterations=iterations,
            )
            cv_conformal = MapieConformalPredictor(
                cv_pipe,
                alpha=alpha,
                cv=min(mapie_cv, int(train_idx.shape[0])),
                random_state=random_seed + fold_idx,
            )
            cv_conformal.fit(x_all[train_idx], y_all[train_idx], groups=groups[train_idx])
            y_hat_f, y_low_f, y_high_f = cv_conformal.predict_interval(x_all[test_idx])
            oof_hat[test_idx] = y_hat_f
            oof_low[test_idx] = y_low_f
            oof_high[test_idx] = y_high_f

        cv_r2 = round(float(r2_score(y_all, oof_hat)), 4)
        cv_mae = round(float(mean_absolute_error(y_all, oof_hat)), 4)
        cv_rmse = round(float(root_mean_squared_error(y_all, oof_hat)), 4)
        cv_picp = round(float(np.mean((y_all >= oof_low) & (y_all <= oof_high))), 4)

        # Fit final CatBoost + MAPIE v1 CV+ model and extract zero-pickle native state.
        final_pipe = _build_esol_pipeline(
            random_seed=random_seed,
            iterations=iterations,
        )
        final_conformal = MapieConformalPredictor(
            final_pipe,
            alpha=alpha,
            cv=min(mapie_cv, n_samples),
            random_state=random_seed,
        )
        final_conformal.fit(x_all, y_all, groups=groups)
        native_model = _NativeEsolConformalModel.from_mapie_conformal(final_conformal)

        resolved_model_id = (
            _sanitize_path_segment(model_id, "model_id")
            if model_id is not None
            else f"qsar_{uuid4().hex[:12]}"
        )
        metadata = CustomQsarModelMetadata(
            model_id=resolved_model_id,
            property_name=prop_clean,
            target_column=resolved_target_col,
            smiles_column=resolved_smiles_col,
            unit=unit.strip() if (unit is not None and unit.strip()) else None,
            alpha=round(float(alpha), 6),
            n_samples=n_samples,
            n_unique_inchikeys=n_unique_iks,
            cv_r2=cv_r2,
            cv_mae=cv_mae,
            cv_rmse=cv_rmse,
            cv_picp=cv_picp,
            created_at=datetime.now(UTC).isoformat(),
        )
        return cls(
            metadata=metadata,
            native_model=native_model,
            train_ood_fps=ood_fps,
        )

    def save_to_bundle_dir(self, bundle_dir: Path) -> Path:
        """Atomically persist native bundle (``.cbm`` + ``calibration.npz`` + ``manifest.json``)."""
        final_dir = bundle_dir.resolve()
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir: Path | None = final_dir.parent / f".tmp_{final_dir.name}_{uuid4().hex[:8]}"
        assert tmp_dir is not None
        try:
            tmp_dir.mkdir(parents=True, exist_ok=False)

            file_hashes: dict[str, str] = {}
            for fold_idx, cb_model in enumerate(self._native_model.fold_models):
                cbm_name = f"fold_{fold_idx}.cbm"
                cbm_path = tmp_dir / cbm_name
                cb_model.save_model(str(cbm_path), format="cbm")
                file_hashes[cbm_name] = _sha256_file(cbm_path)

            cal_path = tmp_dir / "calibration.npz"
            np.savez(
                cal_path,
                imputer_statistics=self._native_model.imputer_statistics,
                scaler_mean=self._native_model.scaler_mean,
                scaler_scale=self._native_model.scaler_scale,
                sample_folds=self._native_model.sample_folds,
                abs_residuals=self._native_model.abs_residuals,
                y_train_std=np.asarray([self._native_model.y_train_std], dtype=np.float64),
            )
            file_hashes["calibration.npz"] = _sha256_file(cal_path)

            fp_hex_list = [DataStructs.BitVectToFPSText(fp) for fp in self._train_ood_fps]
            manifest = {
                "schema_version": _CUSTOM_QSAR_SCHEMA_VERSION,
                "n_folds": len(self._native_model.fold_models),
                "n_features": int(self._native_model.imputer_statistics.shape[1]),
                "file_sha256": file_hashes,
                "metadata": self.metadata.model_dump(mode="json"),
                "train_ood_fps_hex": fp_hex_list,
            }
            manifest_path = tmp_dir / "manifest.json"
            with manifest_path.open("w", encoding="utf-8") as handle:
                json.dump(manifest, handle, sort_keys=True, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())

            _atomic_replace_dir(tmp_dir, final_dir)
            tmp_dir = None
            return final_dir
        finally:
            if tmp_dir is not None and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    def save_for_project(self, project_id: str, storage_dir: Path | None = None) -> Path:
        """Atomically persist bundle under ``STORAGE_DIR/model_cache/custom_qsar/<project_id>``."""
        project_dir = resolve_custom_qsar_dir(project_id, storage_dir=storage_dir)
        safe_model_id = _sanitize_path_segment(self.metadata.model_id, "model_id")
        return self.save_to_bundle_dir(project_dir / safe_model_id)

    @classmethod
    def load_from_bundle_dir(cls, bundle_dir: Path) -> CustomMolecularQsarPredictor:
        """Verify schema & SHA-256 hashes of every file, then hydrate without pickle."""
        resolved_dir = bundle_dir.resolve()
        manifest_path = resolved_dir / "manifest.json"
        if not resolved_dir.is_dir() or not manifest_path.is_file():
            raise FileNotFoundError(
                f"Custom QSAR bundle or manifest.json not found at '{resolved_dir}'."
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid manifest.json structure at '{manifest_path}'.")
        if manifest.get("schema_version") != _CUSTOM_QSAR_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported custom QSAR schema_version '{manifest.get('schema_version')}' "
                f"(expected '{_CUSTOM_QSAR_SCHEMA_VERSION}')."
            )

        metadata = CustomQsarModelMetadata.model_validate(manifest.get("metadata"))
        n_folds = int(manifest.get("n_folds", 0))
        n_features = int(manifest.get("n_features", 0))
        if n_folds < 2 or n_features < 1:
            raise ValueError(
                "Invalid bundle dimensions in manifest "
                f"(n_folds={n_folds}, n_features={n_features})."
            )

        file_hashes = manifest.get("file_sha256")
        if not isinstance(file_hashes, dict):
            raise ValueError("Missing file_sha256 integrity map in manifest.json.")

        required_files = ["calibration.npz"] + [f"fold_{i}.cbm" for i in range(n_folds)]
        for rel_name in required_files:
            fpath = resolved_dir / rel_name
            expected_hash = file_hashes.get(rel_name)
            if not fpath.is_file() or not isinstance(expected_hash, str):
                raise ValueError(f"Missing required bundle artifact '{rel_name}'.")
            actual_hash = _sha256_file(fpath)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"SHA-256 integrity mismatch for '{rel_name}': "
                    f"expected {expected_hash}, got {actual_hash}."
                )

        fp_hex_list = manifest.get("train_ood_fps_hex")
        if not isinstance(fp_hex_list, list) or len(fp_hex_list) < _MIN_VALID_ROWS:
            raise ValueError("Invalid or empty train_ood_fps_hex in manifest.json.")
        reconstructed_fps = [
            DataStructs.CreateFromFPSText(str(hex_str)) for hex_str in fp_hex_list
        ]
        if any(fp is None for fp in reconstructed_fps):
            raise ValueError("Corrupted RDKit FPS fingerprint entry in manifest.json.")

        with np.load(resolved_dir / "calibration.npz", allow_pickle=False) as cal:
            imputer_statistics = np.asarray(cal["imputer_statistics"], dtype=np.float64)
            scaler_mean = np.asarray(cal["scaler_mean"], dtype=np.float64)
            scaler_scale = np.asarray(cal["scaler_scale"], dtype=np.float64)
            sample_folds = np.asarray(cal["sample_folds"], dtype=np.int64)
            abs_residuals = np.asarray(cal["abs_residuals"], dtype=np.float64)
            y_train_std = float(np.asarray(cal["y_train_std"], dtype=np.float64).reshape(-1)[0])

        if imputer_statistics.shape != (n_folds, n_features):
            raise ValueError("imputer_statistics shape mismatch in calibration.npz.")
        if scaler_mean.shape != (n_folds, n_features) or scaler_scale.shape != (
            n_folds,
            n_features,
        ):
            raise ValueError("scaler arrays shape mismatch in calibration.npz.")
        if sample_folds.ndim != 1 or sample_folds.shape != abs_residuals.shape:
            raise ValueError("sample_folds / abs_residuals shape mismatch in calibration.npz.")
        if int(np.max(sample_folds)) >= n_folds or int(np.min(sample_folds)) < 0:
            raise ValueError("sample_folds contains out-of-range fold index.")

        fold_models: list[CatBoostRegressor] = []
        for fold_idx in range(n_folds):
            cb_model = CatBoostRegressor(allow_writing_files=False)
            cb_model.load_model(str(resolved_dir / f"fold_{fold_idx}.cbm"), format="cbm")
            fold_models.append(cb_model)

        native_model = _NativeEsolConformalModel(
            alpha=metadata.alpha,
            fold_models=fold_models,
            imputer_statistics=imputer_statistics,
            scaler_mean=scaler_mean,
            scaler_scale=scaler_scale,
            sample_folds=sample_folds,
            abs_residuals=abs_residuals,
            y_train_std=y_train_std,
        )
        return cls(
            metadata=metadata,
            native_model=native_model,
            train_ood_fps=reconstructed_fps,
        )

    def predict_mols(self, mols: Sequence[RDKitMol]) -> list[CustomQsarPrediction]:
        """Predict conformal intervals and Tanimoto OOD status for a sequence of RDKit mols."""
        if not mols:
            return []

        x_query = np.vstack([_featurize_mol(mol) for mol in mols]).astype(np.float64)
        y_hat, y_low, y_high = self._native_model.predict_interval(x_query)

        results: list[CustomQsarPrediction] = []
        for idx, mol in enumerate(mols):
            hat_val = round(float(y_hat[idx]), 4)
            low_val = round(float(min(y_low[idx], hat_val)), 4)
            high_val = round(float(max(y_high[idx], hat_val)), 4)
            interval = ConformalInterval(
                y_hat=hat_val,
                y_low=low_val,
                y_high=high_val,
                alpha=self.metadata.alpha,
            )
            q_fp = compute_morgan_fingerprint(
                mol,
                radius=_OOD_MORGAN_RADIUS,
                n_bits=_OOD_MORGAN_BITS,
            )
            sims = DataStructs.BulkTanimotoSimilarity(q_fp, self._train_ood_fps)
            max_sim = round(float(min(1.0, max(0.0, max(sims) if sims else 0.0))), 4)
            ood_status = classify_esol_ood_status(max_sim)

            results.append(
                CustomQsarPrediction(
                    property_name=self.metadata.property_name,
                    unit=self.metadata.unit,
                    interval=interval,
                    max_tanimoto=max_sim,
                    ood_status=ood_status,
                )
            )
        return results


def list_project_custom_qsar_models(
    project_id: str,
    storage_dir: Path | None = None,
) -> list[CustomQsarModelMetadata]:
    """List valid persisted custom QSAR models for a project (newest first)."""
    project_dir = resolve_custom_qsar_dir(project_id, storage_dir=storage_dir)
    if not project_dir.is_dir():
        return []

    models: list[CustomQsarModelMetadata] = []
    for entry in sorted(project_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                not isinstance(manifest, dict)
                or manifest.get("schema_version") != _CUSTOM_QSAR_SCHEMA_VERSION
            ):
                continue
            meta = CustomQsarModelMetadata.model_validate(manifest.get("metadata"))
            models.append(meta)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping invalid custom QSAR bundle at '%s': %s", entry, exc)

    models.sort(key=lambda m: (m.created_at, m.model_id), reverse=True)
    return models


def _load_cached_bundle(bundle_dir: Path) -> CustomMolecularQsarPredictor:
    resolved = bundle_dir.resolve()
    manifest_mtime = (resolved / "manifest.json").stat().st_mtime_ns
    cache_key = (str(resolved), manifest_mtime)
    with _BUNDLE_CACHE_LOCK:
        cached = _BUNDLE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    loaded = CustomMolecularQsarPredictor.load_from_bundle_dir(resolved)
    with _BUNDLE_CACHE_LOCK:
        _BUNDLE_CACHE[cache_key] = loaded
    return loaded


def predict_project_custom_qsar(
    project_id: str,
    mols: Sequence[RDKitMol],
    storage_dir: Path | None = None,
) -> list[dict[str, CustomQsarPrediction]]:
    """Run all active custom QSAR models for ``project_id`` across a batch of RDKit mols."""
    if not mols:
        return []

    models = list_project_custom_qsar_models(project_id, storage_dir=storage_dir)
    out: list[dict[str, CustomQsarPrediction]] = [{} for _ in mols]
    if not models:
        return out

    project_dir = resolve_custom_qsar_dir(project_id, storage_dir=storage_dir)
    seen_properties: set[str] = set()
    for meta in models:
        if meta.property_name in seen_properties:
            continue
        bundle_dir = project_dir / meta.model_id
        try:
            predictor = _load_cached_bundle(bundle_dir)
            preds = predictor.predict_mols(mols)
            for idx, pred in enumerate(preds):
                out[idx][meta.property_name] = pred
            seen_properties.add(meta.property_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Skipping unreadable custom QSAR model '%s' in project '%s': %s",
                meta.model_id,
                project_id,
                exc,
            )

    return out
