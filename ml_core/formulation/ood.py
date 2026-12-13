"""Out-of-distribution (OOD) detector using Ledoit-Wolf Mahalanobis + kNN distances."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.distance import pdist
from sklearn.covariance import LedoitWolf
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ml_core.schemas.common import OODStatus

_NORM_EPS = 1e-6
_POSITIVE_DIST_FLOOR = 1e-9


class LedoitWolfKnnOODDetector:
    """Simplex-safe Out-of-Distribution detector combining Ledoit-Wolf Mahalanobis and kNN.

    All preprocessing (median imputation, standard scaling), covariance shrinkage, kNN indexing,
    and p90/p97 quantile thresholds are fitted strictly on ``X_train`` to prevent data leakage.
    """

    def __init__(self, *, max_neighbors: int = 5) -> None:
        if max_neighbors < 1:
            raise ValueError(f"max_neighbors must be >= 1, got {max_neighbors}.")
        self._max_neighbors = max_neighbors
        self._imputer: SimpleImputer | None = None
        self._scaler: StandardScaler | None = None
        self._location: NDArray[np.float64] | None = None
        self._precision: NDArray[np.float64] | None = None
        self._knn: NearestNeighbors | None = None
        self._k: int = 1
        self._med_m: float = 1.0
        self._med_knn: float = 1.0
        self._p90_threshold: float = 0.0
        self._p97_threshold: float = 0.0
        self._is_fitted: bool = False

    @property
    def p90_threshold(self) -> float:
        """90th percentile training OOD score threshold (IN_DOMAIN upper bound)."""
        if not self._is_fitted:
            raise RuntimeError("LedoitWolfKnnOODDetector must be fitted before reading thresholds.")
        return self._p90_threshold

    @property
    def p97_threshold(self) -> float:
        """97th percentile training OOD score threshold (BORDERLINE upper bound)."""
        if not self._is_fitted:
            raise RuntimeError("LedoitWolfKnnOODDetector must be fitted before reading thresholds.")
        return self._p97_threshold

    def _mahalanobis_distances(self, x_scaled: NDArray[np.float64]) -> NDArray[np.float64]:
        assert self._location is not None and self._precision is not None
        diff = x_scaled - self._location
        quad = np.einsum("ij,jk,ik->i", diff, self._precision, diff)
        return np.asarray(np.sqrt(np.maximum(quad, 0.0)), dtype=np.float64)

    def fit(self, X_train: ArrayLike) -> LedoitWolfKnnOODDetector:
        """Fit imputer, scaler, Ledoit-Wolf precision, kNN index, and p90/p97 thresholds."""
        x_arr = np.asarray(X_train, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[0] < 2:
            raise ValueError(
                "LedoitWolfKnnOODDetector.fit requires a 2D X_train array with at least 2 rows."
            )

        n_train, n_features = int(x_arr.shape[0]), int(x_arr.shape[1])

        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        scaler = StandardScaler()
        x_imp = np.asarray(imputer.fit_transform(x_arr), dtype=np.float64)
        x_scaled = np.asarray(scaler.fit_transform(x_imp), dtype=np.float64)

        self._imputer = imputer
        self._scaler = scaler

        # Fit kNN index and compute leave-one-out training kNN distances (drop self distance 0).
        k = min(self._max_neighbors, max(2, n_train - 1)) if n_train >= 3 else 1
        self._k = k
        knn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        knn.fit(x_scaled)
        self._knn = knn

        loo_neighbors = min(k + 1, n_train)
        dists_train, _ = knn.kneighbors(x_scaled, n_neighbors=loo_neighbors)
        d_knn_train = np.asarray(np.mean(dists_train[:, 1:], axis=1), dtype=np.float64)

        is_replicated_doe = float(np.median(d_knn_train)) <= _POSITIVE_DIST_FLOOR
        x_unique = np.unique(np.round(x_scaled, 9), axis=0) if is_replicated_doe else x_scaled

        # Fit Ledoit-Wolf shrinkage covariance (positive definite even on singular simplex data).
        # On heavily replicated DOE tables (>=50% identical rows), fit Ledoit-Wolf on unique
        # design points so replicates do not artificially under-shrink the precision matrix.
        cov_source = x_unique if (is_replicated_doe and x_unique.shape[0] >= 2) else x_scaled
        if float(np.max(np.ptp(cov_source, axis=0))) <= 1e-12:
            self._location = np.mean(cov_source, axis=0).astype(np.float64)
            self._precision = np.eye(n_features, dtype=np.float64)
        else:
            lw = LedoitWolf().fit(cov_source)
            self._location = np.asarray(lw.location_, dtype=np.float64)
            self._precision = np.asarray(lw.precision_, dtype=np.float64)

        d_m_train = self._mahalanobis_distances(x_scaled)

        pos_m = d_m_train[d_m_train > _POSITIVE_DIST_FLOOR]
        self._med_m = float(np.median(pos_m)) if pos_m.size > 0 else 1.0

        pos_knn = d_knn_train[d_knn_train > _POSITIVE_DIST_FLOOR]
        d_knn_cal = d_knn_train

        if is_replicated_doe:
            # Replicated DOE guard (>=50% identical design points): never divide by med_knn=0.
            if pos_knn.size > 0 and float(np.percentile(d_knn_train, 90)) > _POSITIVE_DIST_FLOOR:
                self._med_knn = float(np.median(pos_knn))
            elif x_unique.shape[0] >= 2:
                k_u = min(self._max_neighbors, max(1, int(x_unique.shape[0]) - 1))
                knn_u = NearestNeighbors(
                    n_neighbors=min(k_u + 1, int(x_unique.shape[0])),
                    metric="euclidean",
                )
                knn_u.fit(x_unique)
                du_all, _ = knn_u.kneighbors(
                    x_scaled,
                    n_neighbors=min(k_u + 1, int(x_unique.shape[0])),
                )
                d_knn_u = np.asarray(np.mean(du_all[:, 1:], axis=1), dtype=np.float64)
                pos_u = d_knn_u[d_knn_u > _POSITIVE_DIST_FLOOR]
                if pos_u.size > 0:
                    self._med_knn = float(np.median(pos_u))
                    d_knn_cal = d_knn_u
                else:
                    pair_dists = pdist(x_unique, metric="euclidean")
                    pos_pair = pair_dists[pair_dists > _POSITIVE_DIST_FLOOR]
                    self._med_knn = float(np.median(pos_pair)) if pos_pair.size > 0 else 1.0
            else:
                self._med_knn = 1.0
        else:
            self._med_knn = float(np.median(d_knn_train))

        train_scores = 0.5 * (
            d_m_train / (self._med_m + _NORM_EPS) + d_knn_cal / (self._med_knn + _NORM_EPS)
        )

        p90 = max(0.0, float(np.percentile(train_scores, 90)))
        p97 = max(p90, float(np.percentile(train_scores, 97)))
        self._p90_threshold = p90
        self._p97_threshold = p97
        self._is_fitted = True
        return self

    def score_points(self, X_query: ArrayLike) -> list[tuple[OODStatus, float]]:
        """Score query rows and assign discrete OOD domain status + combined distance."""
        if (
            not self._is_fitted
            or self._imputer is None
            or self._scaler is None
            or self._knn is None
        ):
            raise RuntimeError("LedoitWolfKnnOODDetector must be fitted before scoring points.")

        x_arr = np.asarray(X_query, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)

        x_imp = np.asarray(self._imputer.transform(x_arr), dtype=np.float64)
        x_scaled = np.asarray(self._scaler.transform(x_imp), dtype=np.float64)

        d_m = self._mahalanobis_distances(x_scaled)
        dists, _ = self._knn.kneighbors(x_scaled, n_neighbors=self._k)
        d_knn = np.asarray(np.mean(dists, axis=1), dtype=np.float64)

        scores = 0.5 * (d_m / (self._med_m + _NORM_EPS) + d_knn / (self._med_knn + _NORM_EPS))

        results: list[tuple[OODStatus, float]] = []
        for raw_score in scores:
            score = max(0.0, float(raw_score))
            if score <= self._p90_threshold:
                status = OODStatus.IN_DOMAIN
            elif score <= self._p97_threshold:
                status = OODStatus.BORDERLINE
            else:
                status = OODStatus.OOD_HIGH_RISK
            results.append((status, score))
        return results
