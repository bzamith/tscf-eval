"""Instance-hardness based counterfactual evaluation metrics.

Instance hardness quantifies how difficult an instance is to classify correctly,
independently of any particular model. A counterfactual that lands in an easy region is
arguably a better explanation than one sitting in an ambiguous area: the user is told to
move toward a part of the space where the class is unambiguous.

This module scores a counterfactual by the hardness of the training instances surrounding
it, using hardness values the caller has already computed (for example with PyHard or the
neighbourhood measures of Smith et al.).

Classes
-------
CounterfactualHardness
    Instance hardness of the region a counterfactual lands in.

References
----------
- SMITH, M. R.; MARTINEZ, T.; GIRAUD-CARRIER, C. An instance level analysis of data
  complexity. Machine Learning, v. 95, n. 2, p. 225-256, 2014.
- LORENA, A. C. et al. Trusting my predictions: on the value of instance-level analysis.
  ACM Computing Surveys, 2024.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.neighbors import NearestNeighbors

from tscf_eval.counterfactuals.utils._distance import dtw_distance_vec_multich

from ..base import Metric
from ._utils import ensure_array


class CounterfactualHardness(Metric):
    """Instance hardness of the region a counterfactual lands in.

    For each counterfactual the metric finds its ``k`` nearest training instances and
    aggregates their precomputed hardness scores. A low value means the counterfactual sits
    among instances that classifiers agree on; a high value means it landed in an ambiguous
    region, which undermines the explanation even when the label did flip.

    Unlike ``Robustness``, which characterises the *mapping* from query to counterfactual,
    this metric characterises *where the counterfactual ended up*. The two answer different
    questions and can move in opposite directions.

    Parameters
    ----------
    k : int, default 5
        Number of training neighbours whose hardness is aggregated.
    aggregate : {"mean", "max"}, default "mean"
        How to combine the neighbours' hardness. ``"max"`` is the pessimistic reading:
        the counterfactual is only as good as the hardest instance near it.
    distance : {"euclidean", "dtw"}, default "dtw"
        Metric used to find the neighbours. DTW is the default because these are time
        series: Euclidean compares fixed time indices and calls two series far apart when
        they differ only by a small shift, which puts the counterfactual in the wrong
        neighbourhood and so reads the hardness of the wrong region.
    relative : bool, default False
        When ``True``, report the counterfactual's hardness minus the query's, so the score
        becomes "how much easier is the region the counterfactual moved to". Negative
        values then mean the counterfactual improved on the query.

    Notes
    -----
    ``compute`` requires ``X_train`` and ``hardness_scores``; the latter must hold one value
    per training instance, in the same order as ``X_train``. Hardness is not derived here:
    any per-instance measure can be supplied, which keeps the metric agnostic to how
    hardness was defined.
    """

    direction = "minimize"  # Landing in an easy region is better

    def __init__(
        self,
        k: int = 5,
        aggregate: Literal["mean", "max"] = "mean",
        relative: bool = False,
        distance: Literal["euclidean", "dtw"] = "dtw",
    ):
        """Initialize the CounterfactualHardness metric.

        Parameters
        ----------
        k : int, default 5
            Number of training neighbours to aggregate over.
        aggregate : {"mean", "max"}, default "mean"
            Aggregation applied to the neighbours' hardness values.
        relative : bool, default False
            Report hardness relative to the query's own region.
        distance : {"euclidean", "dtw"}, default "dtw"
            Metric used to find the neighbours.

        Raises
        ------
        ValueError
            If ``k`` is smaller than 1, or ``aggregate`` or ``distance`` is not recognised.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        if aggregate not in ("mean", "max"):
            raise ValueError("aggregate must be one of {'mean', 'max'}")
        if distance not in ("euclidean", "dtw"):
            raise ValueError("distance must be one of {'euclidean', 'dtw'}")
        self.k = int(k)
        self.aggregate = aggregate
        self.relative = bool(relative)
        self.distance = distance

    def name(self) -> str:
        """Return the metric name.

        Returns
        -------
        str
            ``'cf_hardness_relative'`` when ``relative`` is set, otherwise
            ``'cf_hardness'``.
        """
        return "cf_hardness_relative" if self.relative else "cf_hardness"

    def _neighbour_indices(self, points: np.ndarray, X_train: np.ndarray, k: int) -> np.ndarray:
        """Indices of the k nearest training instances for each row of ``points``."""
        if self.distance == "dtw":
            # Distances are computed row by row rather than through NearestNeighbors:
            # sklearn's precomputed mode would need the full training-by-training matrix,
            # which is quadratic in the training set and never used here.
            indices = np.empty((len(points), k), dtype=int)
            for i, point in enumerate(points):
                d = dtw_distance_vec_multich(point, X_train)
                indices[i] = np.argsort(d)[:k]
            return indices

        searcher = NearestNeighbors(n_neighbors=k).fit(X_train.reshape(len(X_train), -1))
        _, indices = searcher.kneighbors(points.reshape(len(points), -1))
        return np.asarray(indices)

    def _region_hardness(
        self,
        points: np.ndarray,
        X_train: np.ndarray,
        hardness: np.ndarray,
        k: int,
    ) -> np.ndarray:
        """Aggregate neighbour hardness for each row of ``points``."""
        neighbour_hardness = hardness[self._neighbour_indices(points, X_train, k)]
        if self.aggregate == "max":
            return np.asarray(np.max(neighbour_hardness, axis=1))
        return np.asarray(np.mean(neighbour_hardness, axis=1))

    def compute(
        self,
        X: np.ndarray,
        X_cf: np.ndarray,
        X_train: np.ndarray | None = None,
        hardness_scores: np.ndarray | None = None,
        **kwargs,
    ) -> float:
        """Compute the hardness of the region the counterfactuals land in.

        Parameters
        ----------
        X : np.ndarray
            Original instances of shape ``(M, ...)``. Only used when ``relative`` is set.
        X_cf : np.ndarray
            Counterfactual instances of shape ``(M, ...)``.
        X_train : np.ndarray
            Training instances of shape ``(N, ...)``, matching ``hardness_scores``.
        hardness_scores : np.ndarray
            Per-instance hardness of shape ``(N,)``, aligned with ``X_train``.
        **kwargs
            Additional keyword arguments (unused).

        Returns
        -------
        float
            Mean region hardness across counterfactuals, in the units of the supplied
            hardness measure. When ``relative`` is set, the mean difference against the
            queries' own regions.

        Raises
        ------
        ValueError
            If ``X_train`` or ``hardness_scores`` is missing, or their lengths differ.
        """
        X_cf = ensure_array(X_cf)

        if X_train is None or hardness_scores is None:
            raise ValueError(
                "CounterfactualHardness requires 'X_train' and 'hardness_scores' "
                "(one hardness value per training instance)"
            )

        X_train = ensure_array(X_train)
        hardness = np.asarray(hardness_scores, dtype=float).ravel()

        if len(hardness) != len(X_train):
            raise ValueError(
                f"hardness_scores has {len(hardness)} entries but X_train has {len(X_train)}"
            )
        if len(X_cf) == 0:
            return float("nan")

        k = min(self.k, len(X_train))
        cf_hardness = self._region_hardness(X_cf, X_train, hardness, k)

        if not self.relative:
            return float(np.mean(cf_hardness))

        X = ensure_array(X)
        query_hardness = self._region_hardness(X, X_train, hardness, k)
        return float(np.mean(cf_hardness - query_hardness))
