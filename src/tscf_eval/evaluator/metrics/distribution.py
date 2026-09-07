"""Distribution-based counterfactual evaluation metrics.

This module provides metrics that evaluate counterfactuals based on their
relationship to the data distribution: Plausibility and Diversity.

Classes
-------
Plausibility
    Evaluates whether counterfactuals lie within the training data distribution.
Diversity
    Measures diversity among multiple counterfactuals for the same query.
"""

from __future__ import annotations

from typing import Any, Literal
import warnings

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.utils.extmath import randomized_svd

from tscf_eval.counterfactuals.utils._distance import dtw_distance_vec_multich

from ..base import Metric
from ._utils import ensure_array


class Plausibility(Metric):
    """Plausibility scored via an outlier detector.

    Evaluates whether counterfactuals lie within the training data
    distribution using outlier detection methods.

    Parameters
    ----------
    method : {'lof', 'if', 'mp_ocsvm', 'dtw_lof'}, default 'dtw_lof'
        Detector backend:

        - ``'lof'``: LocalOutlierFactor in novelty mode (Breunig et al., 2000).
        - ``'if'``: IsolationForest (Liu et al., 2008).
        - ``'mp_ocsvm'``: Matrix Profile features (Yeh et al., 2016) with OneClassSVM.
        - ``'dtw_lof'``: LOF with DTW distance (precomputed distance matrix).
          Uses ``tslearn`` for DTW; falls back to Euclidean if unavailable.
          More appropriate for time series as it respects temporal alignment.
    **kwargs
        Additional arguments passed to the detector.

    Notes
    -----
    When optional packages (e.g., ``stumpy``) are unavailable, the
    implementation falls back to safe alternatives.
    """

    direction = "maximize"

    def __init__(self, method: Literal["lof", "if", "mp_ocsvm", "dtw_lof"] = "dtw_lof", **kwargs):
        """Initialize the Plausibility metric.

        Parameters
        ----------
        method : {"lof", "if", "mp_ocsvm", "dtw_lof"}, default "dtw_lof"
            Outlier detection backend to use.
        **kwargs
            Additional arguments passed to the underlying detector.
        """
        self.method = method
        self.kwargs = kwargs
        # Cache fitted detectors to avoid refitting on the same training data.
        # Cache key is a tuple of (method, id(train_data), train_data.shape).
        self._detector_cache: dict[tuple, Any] = {}
        self._mp_feature_cache: dict[tuple, tuple[np.ndarray, Any]] = {}

    def name(self) -> str:
        """Return the metric name.

        Returns
        -------
        str
            ``'plausibility_{method}'``.
        """
        return f"plausibility_{self.method}"

    def _get_or_fit_detector(self, Y: np.ndarray, train_id: int) -> Any:
        """Get cached detector or fit a new one.

        Parameters
        ----------
        Y : np.ndarray
            Flattened training data for fitting the detector.
        train_id : int
            Identity of the original training data array (from id()).

        Returns
        -------
        detector
            Fitted LOF or IsolationForest detector.
        """
        cache_key = (self.method, train_id, Y.shape)
        if cache_key in self._detector_cache:
            return self._detector_cache[cache_key]

        if self.method == "lof":
            detector = LocalOutlierFactor(novelty=True, **self.kwargs)
        elif self.method == "if":
            detector = IsolationForest(**self.kwargs)
        else:
            raise ValueError(f"Cannot cache detector for method: {self.method}")

        detector.fit(Y)
        self._detector_cache[cache_key] = detector
        return detector

    def clear_cache(self) -> None:
        """Clear cached fitted detectors and matrix profile features to free memory."""
        self._detector_cache.clear()
        self._mp_feature_cache.clear()

    def compute(
        self,
        X: np.ndarray,
        X_cf: np.ndarray,
        X_train: np.ndarray | None = None,
        **kwargs,
    ) -> float:
        """Compute plausibility score.

        Parameters
        ----------
        X : np.ndarray
            Original instances.
        X_cf : np.ndarray
            Counterfactual instances.
        X_train : np.ndarray, optional
            Training data for fitting the detector. If ``None``, uses ``X``.
        **kwargs
            Ignored.

        Returns
        -------
        float
            Fraction of counterfactuals classified as inliers, in ``[0, 1]``.
        """
        X_train = np.asarray(X_train) if X_train is not None else None
        X_cf = np.asarray(X_cf)
        train_for_detector = X_train if X_train is not None else X
        Y = np.asarray(train_for_detector).reshape(train_for_detector.shape[0], -1)
        Z = X_cf.reshape(X_cf.shape[0], -1)

        # Use id() of the original training data for cache key
        train_id = id(train_for_detector)

        if self.method in ("lof", "if"):
            detector = self._get_or_fit_detector(Y, train_id)
            pred = detector.predict(Z)
            inlier = pred == 1
            return float(np.mean(inlier))
        elif self.method == "mp_ocsvm":
            return self._compute_mp_ocsvm(train_for_detector, X_cf, Y, Z, train_id)
        elif self.method == "dtw_lof":
            return self._compute_dtw_lof(train_for_detector, X_cf, train_id)
        else:
            raise ValueError(f"Unknown plausibility method: {self.method}")

    def _compute_mp_ocsvm(
        self,
        train_for_detector: np.ndarray,
        X_cf: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        train_id: int,
    ) -> float:
        """Compute plausibility using Matrix Profile features with OneClassSVM.

        Parameters
        ----------
        train_for_detector : np.ndarray
            Training data in original shape, used for matrix profile computation.
        X_cf : np.ndarray
            Counterfactual instances in original shape.
        Y : np.ndarray
            Flattened training data, shape ``(n_train, n_features)``.
        Z : np.ndarray
            Flattened counterfactual data, shape ``(n_cf, n_features)``.
        train_id : int
            Identity of the training data array for caching.

        Returns
        -------
        float
            Fraction of counterfactuals classified as inliers, in ``[0, 1]``.
        """
        try:
            import stumpy
        except Exception:
            stumpy = None

        if stumpy is None:
            warnings.warn(
                "stumpy is not installed. Plausibility(method='mp_ocsvm') is falling "
                "back to OneClassSVM on flattened features instead of Matrix Profile "
                "features. Install stumpy for proper matrix profile computation: "
                "pip install stumpy",
                UserWarning,
                stacklevel=2,
            )
            # Fallback: use cached OneClassSVM on flattened features
            cache_key = ("mp_ocsvm_fallback", train_id, Y.shape)
            if cache_key in self._detector_cache:
                oc = self._detector_cache[cache_key]
            else:
                oc = OneClassSVM(**self.kwargs)
                oc.fit(Y)
                self._detector_cache[cache_key] = oc
            pred = oc.predict(Z)
            inlier = pred == 1
            return float(np.mean(inlier))

        def _mp_feature(series: np.ndarray, train_set: np.ndarray) -> float:
            """Compute mean matrix profile distance of a series against a training set.

            Parameters
            ----------
            series : np.ndarray
                Query time series.
            train_set : np.ndarray
                Training set to compare against.

            Returns
            -------
            float
                Mean of the minimum matrix profile distances.
            """
            q = np.asarray(series).reshape(-1)
            mins = []
            for t in train_set:
                tflat = np.asarray(t).reshape(-1)
                try:
                    if tflat.size < q.size:
                        prof = stumpy.core.mass(tflat, q)
                    else:
                        prof = stumpy.core.mass(q, tflat)
                    mins.append(float(np.min(prof)))
                except Exception:
                    L = q.size
                    if tflat.size < L:
                        mins.append(float(np.linalg.norm(q - tflat)))
                    else:
                        windows = np.lib.stride_tricks.sliding_window_view(tflat, L)
                        d = np.sqrt(np.sum((windows - q) ** 2, axis=1))
                        mins.append(float(np.min(d)))
            return float(np.mean(mins))

        # Check if we have cached train features and fitted SVM for this training data
        cache_key = ("mp_ocsvm", train_id, train_for_detector.shape)
        if cache_key in self._mp_feature_cache:
            train_feats, oc = self._mp_feature_cache[cache_key]
        else:
            train_feats = np.array(
                [
                    _mp_feature(train_for_detector[i], train_for_detector)
                    for i in range(train_for_detector.shape[0])
                ]
            )
            train_feats = train_feats.reshape(-1, 1)
            oc = OneClassSVM(**self.kwargs)
            oc.fit(train_feats)
            self._mp_feature_cache[cache_key] = (train_feats, oc)

        cf_feats = np.array(
            [_mp_feature(X_cf[j].reshape(-1), train_for_detector) for j in range(X_cf.shape[0])]
        )
        cf_feats = cf_feats.reshape(-1, 1)

        # Use cached fitted SVM (oc was retrieved from cache or just fitted above)
        pred = oc.predict(cf_feats)
        inlier = pred == 1
        return float(np.mean(inlier))

    def _compute_dtw_lof(
        self,
        X_train: np.ndarray,
        X_cf: np.ndarray,
        train_id: int,
    ) -> float:
        """Compute plausibility using LOF with precomputed DTW distances.

        Builds a full DTW distance matrix between training data and
        counterfactuals, then uses LOF in ``metric="precomputed"`` mode.
        This respects temporal alignment, unlike the flat LOF/IF methods.

        Parameters
        ----------
        X_train : np.ndarray
            Training data in original shape, shape ``(n_train, ...)``.
        X_cf : np.ndarray
            Counterfactual instances, shape ``(n_cf, ...)``.
        train_id : int
            Identity of the training data array for caching.

        Returns
        -------
        float
            Fraction of counterfactuals classified as inliers, in ``[0, 1]``.
        """
        N_train = X_train.shape[0]
        N_cf = X_cf.shape[0]

        # Check cache for pre-fitted LOF and training distance matrix
        cache_key = ("dtw_lof", train_id, X_train.shape)

        if cache_key in self._detector_cache:
            lof, D_train = self._detector_cache[cache_key]
        else:
            # Compute pairwise DTW distance matrix for training data
            D_train = np.zeros((N_train, N_train), dtype=float)
            for i in range(N_train):
                # dtw_distance_vec_multich(x, B) returns distances from x to each row of B
                D_train[i] = dtw_distance_vec_multich(X_train[i], X_train)
            # Ensure symmetry (numerical precision)
            D_train = 0.5 * (D_train + D_train.T)

            # Filter kwargs: only pass LOF-compatible arguments
            lof_kwargs = {
                k: v
                for k, v in self.kwargs.items()
                if k
                in (
                    "n_neighbors",
                    "algorithm",
                    "leaf_size",
                    "contamination",
                    "n_jobs",
                )
            }
            lof = LocalOutlierFactor(novelty=True, metric="precomputed", **lof_kwargs)
            lof.fit(D_train)
            self._detector_cache[cache_key] = (lof, D_train)

        # Compute distance matrix from each CF to each training instance
        D_cf = np.zeros((N_cf, N_train), dtype=float)
        for i in range(N_cf):
            D_cf[i] = dtw_distance_vec_multich(X_cf[i], X_train)

        pred = lof.predict(D_cf)
        inlier = pred == 1
        return float(np.mean(inlier))


class Diversity(Metric):
    """Diversity of multiple counterfactuals using DPP-inspired log-determinant.

    Measures diversity among multiple counterfactuals for the same query.
    Higher values indicate more diverse counterfactuals.

    Parameters
    ----------
    distance : {"euclidean", "dtw"}, default "dtw"
        Distance function used to build the pairwise distance matrix
        between counterfactuals for each query.

        - ``"euclidean"``: Euclidean distance on flattened vectors.
        - ``"dtw"``: Per-channel DTW distance (averaged across channels).
          Requires ``tslearn``; falls back to Euclidean if unavailable.

    Notes
    -----
    Expects ``X_cf`` with shape ``(M, K, ...)`` where ``K`` is the number of
    counterfactuals per query.

    See Mothilal et al. (2020) and Kulesza & Taskar (2012) for details.
    """

    direction = "maximize"

    def __init__(self, distance: Literal["euclidean", "dtw"] = "dtw"):
        """Initialize the Diversity metric.

        Parameters
        ----------
        distance : {"euclidean", "dtw"}, default "dtw"
            Distance function for building pairwise distance matrices.
        """
        self.distance = distance

    def name(self) -> str:
        """Return the metric name.

        Returns
        -------
        str
            ``'diversity_dpp'`` for Euclidean distance or
            ``'diversity_dpp_dtw'`` for DTW distance.
        """
        if self.distance == "dtw":
            return "diversity_dpp_dtw"
        return "diversity_dpp"

    def compute(
        self,
        X: np.ndarray,
        X_cf: np.ndarray,
        max_components: int = 50,
        **kwargs,
    ) -> float:
        """Compute diversity score.

        Parameters
        ----------
        X : np.ndarray
            Original instances.
        X_cf : np.ndarray
            Counterfactual instances of shape ``(M, K, ...)`` where ``K`` is
            the number of counterfactuals per query.
        max_components : int, default 50
            Maximum number of components for randomized SVD approximation.
        **kwargs
            May contain ``_X_cf_all`` with full counterfactuals when the
            benchmark passes first-CF-only as ``X_cf`` for other metrics.

        Returns
        -------
        float
            Diversity score (higher = more diverse). Returns ``np.nan`` if
            ``X_cf`` has fewer than 3 dimensions (single CF per query).

        Raises
        ------
        ValueError
            If ``distance`` is not a supported value.
        """
        # Use _X_cf_all if provided (contains all k counterfactuals per instance)
        X_cfs = np.asarray(kwargs.get("_X_cf_all", X_cf))
        if X_cfs.ndim < 3:
            # Single counterfactual per query - diversity is not applicable
            return float("nan")
        M, K = X_cfs.shape[:2]
        logdets: list[float] = []
        for i in range(M):
            D = self._pairwise_distances(X_cfs[i], K)
            Kmat = 1.0 / (1.0 + D + 1e-12)
            Kmat = 0.5 * (Kmat + Kmat.T)
            if max_components >= K:
                try:
                    sign, logdet = np.linalg.slogdet(Kmat)
                    logdets.append(float(logdet) if sign > 0 else float(-np.inf))
                except Exception:
                    vals = np.linalg.eigvalsh(Kmat)
                    vals = vals[vals > 0]
                    logdets.append(float(np.sum(np.log(vals))) if vals.size else float(-np.inf))
            else:
                try:
                    r = min(max_components, K - 1)
                    _, Svals, _ = randomized_svd(Kmat, n_components=r)
                    approx_logdet = float(np.sum(np.log(Svals + 1e-12)))
                    logdets.append(approx_logdet)
                except Exception:
                    vals = np.linalg.eigvalsh(Kmat)
                    vals = vals[vals > 0]
                    logdets.append(float(np.sum(np.log(vals))) if vals.size else float(-np.inf))

        valid = [ld for ld in logdets if np.isfinite(ld) and ld > -1e300]
        if not valid:
            return float("nan")
        mean_logdet = float(np.mean(valid))
        return float(np.exp(mean_logdet))

    def _pairwise_distances(self, cfs: np.ndarray, K: int) -> np.ndarray:
        """Compute pairwise distance matrix between K counterfactuals.

        Parameters
        ----------
        cfs : np.ndarray
            Counterfactuals for a single query, shape ``(K, ...)``.
        K : int
            Number of counterfactuals.

        Returns
        -------
        np.ndarray
            Pairwise distance matrix of shape ``(K, K)``.
        """
        if self.distance == "euclidean":
            S = cfs.reshape(K, -1)
            D: np.ndarray = np.sqrt(((S[:, None, :] - S[None, :, :]) ** 2).sum(axis=2))
            return D
        if self.distance == "dtw":
            D = np.zeros((K, K), dtype=float)
            for j in range(K):
                D[j] = dtw_distance_vec_multich(cfs[j], cfs)
            D = 0.5 * (D + D.T)
            return D
        raise ValueError(f"Unknown distance: {self.distance!r}. Expected 'euclidean' or 'dtw'.")


class Connectedness(Metric):
    """Whether a counterfactual is linked to the training data by a continuous path.

    Plausibility asks whether a counterfactual looks like an inlier on its own. Connectedness
    asks something stricter: can the counterfactual be reached from a genuine training
    instance of its own class without crossing empty space? A counterfactual that sits in a
    pocket of low density, disconnected from real examples, is a poor explanation even if an
    outlier detector tolerates it.

    The check builds an epsilon-neighbourhood graph over the training instances of the
    counterfactual's predicted class and asks whether the counterfactual attaches to the
    graph's largest connected component. The threshold epsilon is derived from the training
    data itself, as a quantile of each instance's distance to its nearest neighbour, so the
    metric adapts to how tightly a dataset is packed.

    Parameters
    ----------
    quantile : float, default 0.9
        Quantile of the training nearest-neighbour distances used as the connection radius.
        Larger values connect more aggressively and make the test more permissive.
    min_component_size : int, default 2
        Smallest connected component that still counts as data manifold.
    distance : {"euclidean", "dtw"}, default "dtw"
        Metric used to build the neighbourhood graph and to attach counterfactuals to it.
        DTW is the default because these are time series: Euclidean compares fixed time
        indices, so two series differing only by a small shift look far apart and the
        manifold fragments into components that are not really separate. Components below
        this size are treated as isolated outliers and cannot vouch for a counterfactual.

    Notes
    -----
    Distances are Euclidean on flattened series. This follows the epsilon-chainability idea
    used to formalise connectedness for counterfactuals; see Laugel et al. (2019).

    References
    ----------
    - LAUGEL, T. et al. The dangers of post-hoc interpretability: unjustified counterfactual
      explanations. IJCAI 2019.
    """

    direction = "maximize"  # Being connected to real data is better

    def __init__(
        self,
        quantile: float = 0.9,
        min_component_size: int = 2,
        distance: Literal["euclidean", "dtw"] = "dtw",
    ):
        """Initialize the Connectedness metric.

        Parameters
        ----------
        quantile : float, default 0.9
            Quantile of training nearest-neighbour distances used as the radius.
        min_component_size : int, default 2
            Smallest connected component that still counts as data manifold.
        distance : {"euclidean", "dtw"}, default "dtw"
            Metric used for the neighbourhood graph.

        Raises
        ------
        ValueError
            If quantile is outside (0, 1] or min_component_size is below 1.
        """
        if not 0 < quantile <= 1:
            raise ValueError("quantile must be in (0, 1]")
        if min_component_size < 1:
            raise ValueError("min_component_size must be >= 1")
        if distance not in ("euclidean", "dtw"):
            raise ValueError("distance must be one of {'euclidean', 'dtw'}")
        self.quantile = float(quantile)
        self.min_component_size = int(min_component_size)
        self.distance = distance

    def _pairwise(self, A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
        """Pairwise distances under the configured metric.

        With ``B`` omitted this is the square matrix of ``A`` against itself. The result is
        handed to scikit-learn as a precomputed matrix, so the graph and the attachment test
        share the notion of closeness that the radius was derived from.
        """
        target = A if B is None else B
        if self.distance == "dtw":
            return np.vstack([dtw_distance_vec_multich(row, target) for row in A])
        a_flat = A.reshape(len(A), -1)
        b_flat = target.reshape(len(target), -1)
        return np.asarray(np.linalg.norm(a_flat[:, None, :] - b_flat[None, :, :], axis=2))

    def name(self) -> str:
        """Return the metric name.

        Returns
        -------
        str
            'connectedness'.
        """
        return "connectedness"

    def compute(
        self,
        X: np.ndarray,
        X_cf: np.ndarray,
        X_train: np.ndarray | None = None,
        model=None,
        y_train: np.ndarray | None = None,
        **kwargs,
    ) -> float:
        """Compute the fraction of counterfactuals connected to the training manifold.

        Parameters
        ----------
        X : np.ndarray
            Original instances of shape (M, ...). Unused, kept for API symmetry.
        X_cf : np.ndarray
            Counterfactual instances of shape (M, ...).
        X_train : np.ndarray
            Training instances of shape (N, ...).
        model : object, optional
            Classifier with predict. When given, each counterfactual is compared only
            against training instances the model assigns to the counterfactual's own class,
            which is the stricter and more meaningful test.
        y_train : np.ndarray, optional
            Training labels, used instead of model when the latter is absent.
        **kwargs
            Additional keyword arguments (unused).

        Returns
        -------
        float
            Fraction of counterfactuals in [0, 1] that attach to the training manifold.

        Raises
        ------
        ValueError
            If X_train is missing.
        """
        from scipy.sparse.csgraph import connected_components
        from sklearn.neighbors import radius_neighbors_graph

        X_cf = ensure_array(X_cf)
        if X_train is None:
            raise ValueError("Connectedness requires 'X_train'")
        X_train = ensure_array(X_train)

        if len(X_cf) == 0 or len(X_train) < 2:
            return float("nan")

        n_train, n_cf = len(X_train), len(X_cf)

        # Judge each counterfactual against the class it claims to belong to, when that is
        # knowable. Without a model the counterfactual's class is unknown, so the whole
        # training set is treated as a single manifold - a weaker but still valid test.
        groups: list[tuple[np.ndarray, np.ndarray]] = []
        if model is not None and hasattr(model, "predict"):
            train_labels = np.asarray(model.predict(X_train))
            cf_labels = np.asarray(model.predict(X_cf))
            for label in np.unique(cf_labels):
                groups.append((train_labels == label, np.flatnonzero(cf_labels == label)))
        elif y_train is not None:
            # Labels describe the training data only; compare against every class in turn
            # and count a counterfactual as connected if any class manifold accepts it
            train_labels = np.asarray(y_train)
            all_cfs = np.arange(n_cf)
            for label in np.unique(train_labels):
                groups.append((train_labels == label, all_cfs))
        else:
            groups.append((np.ones(n_train, dtype=bool), np.arange(n_cf)))

        attached = np.zeros(n_cf, dtype=bool)
        for mask, targets in groups:
            members = X_train[mask]
            if len(members) < 2 or len(targets) == 0:
                continue

            # Distances are precomputed under the configured metric and handed to sklearn as
            # a matrix, so the graph and the attachment test below use the same notion of
            # closeness that the radius was derived from.
            d_members = self._pairwise(members)

            # Radius taken from the data's own scale: how far a training point typically
            # sits from its nearest neighbour
            np.fill_diagonal(d_members, np.inf)
            radius = float(np.quantile(d_members.min(axis=1), self.quantile))
            np.fill_diagonal(d_members, 0.0)
            if radius <= 0:
                continue

            graph = radius_neighbors_graph(
                d_members, radius=radius, mode="connectivity", metric="precomputed"
            )
            n_comp, comp_labels = connected_components(graph, directed=False)
            sizes = np.bincount(comp_labels, minlength=n_comp)

            # Any component large enough counts as manifold: a class may legitimately have
            # several modes, and attaching to a smaller one is still attaching to real data.
            # Only isolated points, below min_component_size, are rejected.
            keep = np.isin(comp_labels, np.flatnonzero(sizes >= self.min_component_size))
            if not keep.any():
                continue
            manifold = members[keep]

            # A counterfactual is connected when it falls within the same radius of a point
            # on the manifold, i.e. it extends the chain rather than floating away from it
            d_cf = self._pairwise(X_cf[targets], manifold)
            attached[targets] |= d_cf.min(axis=1) <= radius

        return float(np.mean(attached))
