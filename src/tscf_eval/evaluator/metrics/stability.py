"""Stability-based counterfactual evaluation metrics.

This module provides the Robustness metric that estimates local
Lipschitz-like stability of counterfactual generation.

The concept of Lipschitz continuity is used to assess how sensitive
a counterfactual generation method is to small perturbations in the
input space. Lower Lipschitz constants indicate more stable methods.

Classes
-------
Robustness
    Estimates sensitivity of counterfactuals using k-nearest neighbor analysis.
PerturbationStability
    Measures how far a counterfactual moves when its own query is perturbed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from sklearn.neighbors import NearestNeighbors

from tscf_eval.counterfactuals.utils._distance import dtw_distance_vec_multich

from ..base import Metric
from ._utils import ensure_array

if TYPE_CHECKING:
    from collections.abc import Sequence


class Robustness(Metric):
    """Local Lipschitz-like robustness estimate using k-nearest neighbors.

    This metric estimates how sensitive counterfactuals are relative to
    the original inputs by scanning local neighbor pairs. For each instance
    i and its k nearest neighbors j (excluding i) it computes the ratio
    ``d(x_cf[i], x_cf[j]) / d(x[i], x[j])``. Larger values indicate that
    small perturbations in the original space can produce larger changes in
    the counterfactual space, i.e., lower local robustness.

    Parameters
    ----------
    k : int, optional
        Number of neighbors to consider. Default is 5. If the dataset has
        fewer instances than ``k + 1``, the number of neighbors is reduced
        accordingly.
    distance : {"euclidean", "dtw"}, default "dtw"
        Distance function to use.

        - ``"euclidean"``: Euclidean distance on flattened vectors.
        - ``"dtw"``: Per-channel DTW distance (averaged across channels).
          Requires ``tslearn``; falls back to Euclidean if unavailable.

    See Ates et al. (2021) for details.
    """

    direction = "minimize"  # Lower Lipschitz ratio means more stable/robust

    def __init__(self, k: int = 5, distance: Literal["euclidean", "dtw"] = "dtw"):
        """Initialize the Robustness metric.

        Parameters
        ----------
        k : int, default 5
            Number of nearest neighbors to consider.
        distance : {"euclidean", "dtw"}, default "dtw"
            Distance function to use.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        if distance not in ("euclidean", "dtw"):
            raise ValueError("distance must be one of {'euclidean', 'dtw'}")
        self.k = int(k)
        self.distance = distance

    def name(self) -> str:
        """Return the metric name.

        Returns
        -------
        str
            ``'robustness_lipschitz'`` for Euclidean distance or
            ``'robustness_lipschitz_dtw'`` for DTW distance.
        """
        if self.distance == "dtw":
            return "robustness_lipschitz_dtw"
        return "robustness_lipschitz"

    def compute(
        self,
        X: np.ndarray,
        X_cf: np.ndarray,
        X_train: np.ndarray | None = None,
        **kwargs,
    ) -> float:
        """Compute robustness score.

        Parameters
        ----------
        X : np.ndarray
            Original instances of shape ``(M, ...)``.
        X_cf : np.ndarray
            Counterfactual instances of shape ``(M, ...)``.
        X_train : np.ndarray, optional
            Training data (unused, present for API compatibility).
        **kwargs
            Additional keyword arguments (unused).

        Returns
        -------
        float
            95th-percentile neighbor ratio (>= 0). Returns 0.0 when there
            are not enough instances to form neighbor pairs.
        """
        X = ensure_array(X)
        X_cf = ensure_array(X_cf)
        M = X.shape[0]
        if M <= 1:
            return 0.0

        if self.distance == "dtw":
            return self._compute_dtw(X, X_cf, M)
        if self.distance == "euclidean":
            return self._compute_euclidean(X, X_cf, M)
        raise ValueError(f"Unknown distance: {self.distance!r}. Expected 'euclidean' or 'dtw'.")

    def _compute_euclidean(self, X: np.ndarray, X_cf: np.ndarray, M: int) -> float:
        """Compute robustness using Euclidean distance.

        Parameters
        ----------
        X : np.ndarray
            Original instances, shape ``(M, ...)``.
        X_cf : np.ndarray
            Counterfactual instances, same shape as ``X``.
        M : int
            Number of instances.

        Returns
        -------
        float
            95th-percentile neighbor ratio (>= 0).
        """
        n_neighbors = min(self.k + 1, M)
        X_flat = X.reshape(M, -1)
        X_cf_flat = X_cf.reshape(M, -1)

        nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(X_flat)
        _, indices = nbrs.kneighbors(X_flat)

        eps = 1e-12
        neigh_idx = indices[:, 1:]  # (M, k)

        X_neigh = X_flat[neigh_idx]  # (M, k, D)
        X_cf_neigh = X_cf_flat[neigh_idx]  # (M, k, D)

        diff_orig = X_flat[:, None, :] - X_neigh
        diff_cf = X_cf_flat[:, None, :] - X_cf_neigh

        norms_orig = np.sqrt(np.sum(diff_orig**2, axis=2))
        norms_cf = np.sqrt(np.sum(diff_cf**2, axis=2))

        norms_orig_safe = np.maximum(norms_orig, eps)
        ratios = norms_cf / norms_orig_safe

        if ratios.size == 0:
            return 0.0
        return float(np.percentile(ratios, 95))

    def _compute_dtw(self, X: np.ndarray, X_cf: np.ndarray, M: int) -> float:
        """Compute robustness using DTW distance.

        Builds precomputed pairwise DTW distance matrices for both X and
        X_cf, finds k-nearest neighbors in DTW space, and computes the
        Lipschitz-like ratio using DTW distances.

        Parameters
        ----------
        X : np.ndarray
            Original instances, shape ``(M, ...)``.
        X_cf : np.ndarray
            Counterfactual instances, same shape as ``X``.
        M : int
            Number of instances.

        Returns
        -------
        float
            95th-percentile neighbor ratio (>= 0).
        """
        # Build pairwise DTW distance matrix for X
        D_X = np.zeros((M, M), dtype=float)
        for i in range(M):
            D_X[i] = dtw_distance_vec_multich(X[i], X)
        D_X = 0.5 * (D_X + D_X.T)

        # Build pairwise DTW distance matrix for X_cf
        D_cf = np.zeros((M, M), dtype=float)
        for i in range(M):
            D_cf[i] = dtw_distance_vec_multich(X_cf[i], X_cf)
        D_cf = 0.5 * (D_cf + D_cf.T)

        # Find k-nearest neighbors using precomputed DTW distances on X
        n_neighbors = min(self.k + 1, M)
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric="precomputed").fit(D_X)
        _, indices = nbrs.kneighbors(D_X)

        eps = 1e-12
        neigh_idx = indices[:, 1:]  # (M, k)

        # Gather pairwise distances for each instance and its neighbors
        row_idx = np.arange(M)[:, None]  # (M, 1)
        norms_orig = D_X[row_idx, neigh_idx]  # (M, k)
        norms_cf = D_cf[row_idx, neigh_idx]  # (M, k)

        norms_orig_safe = np.maximum(norms_orig, eps)
        ratios = norms_cf / norms_orig_safe

        if ratios.size == 0:
            return 0.0
        return float(np.percentile(ratios, 95))


class PerturbationStability(Metric):
    """Stability of a counterfactual under small perturbations of its own query.

    Robustness estimates sensitivity by comparing the counterfactuals of *different*
    neighbouring instances, which conflates two effects: how sensitive the explainer is,
    and how heterogeneous those neighbours happen to be. This metric isolates the first, by
    perturbing a single query and regenerating its counterfactual. It is the reading usually
    stated in words: the counterfactual should be stable when the input undergoes small
    variations.

    Because it needs counterfactuals that do not exist yet, the perturbed inputs and their
    counterfactuals are supplied by the caller, who must re-run the explainer on them.

    Two quantities are reported:

    - stability_variance: dispersion of the perturbed counterfactuals around their own
      centroid, divided by the dispersion of the perturbed inputs. Zero means the explainer
      returns essentially the same counterfactual whatever the perturbation.
    - stability_lipschitz_local: mean ratio d(cf_0, cf_p) / d(x_0, x_p), i.e. how
      much output movement each unit of input movement buys.

    Parameters
    ----------
    aggregate : {"mean", "p95"}, default "mean"
        Summary applied across instances. "p95" matches the worst-case flavour of
        Robustness; "mean" is less sensitive to a single bad instance.
    eps : float, default 1e-12
        Floor applied to input distances, so a perturbation that leaves the input unchanged
        does not divide by zero.
    distance : {"euclidean", "dtw"}, default "dtw"
        Metric used for both the input and output displacements, matching ``Robustness`` so
        the two readings of sensitivity stay comparable. Euclidean compares fixed time
        indices, which reports a large output movement for a counterfactual that merely
        shifted in time.

    Notes
    -----
    Unlike the other metrics in this package, this one cannot be computed from stored
    counterfactuals alone: building cf_sets means running the explainer once per
    perturbed copy, which multiplies generation cost by the number of perturbations.
    """

    direction = "minimize"  # Less output movement per unit of input change is better

    def __init__(
        self,
        aggregate: Literal["mean", "p95"] = "mean",
        eps: float = 1e-12,
        distance: Literal["euclidean", "dtw"] = "dtw",
    ):
        """Initialize the PerturbationStability metric.

        Parameters
        ----------
        aggregate : {"mean", "p95"}, default "mean"
            Summary applied across instances.
        eps : float, default 1e-12
            Floor for input distances.
        distance : {"euclidean", "dtw"}, default "dtw"
            Metric used for the displacements.

        Raises
        ------
        ValueError
            If aggregate is not recognised.
        """
        if aggregate not in ("mean", "p95"):
            raise ValueError("aggregate must be one of {'mean', 'p95'}")
        if distance not in ("euclidean", "dtw"):
            raise ValueError("distance must be one of {'euclidean', 'dtw'}")
        self.aggregate = aggregate
        self.eps = float(eps)
        self.distance = distance

    def _dist(self, a: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Distance from one series to each row of ``B``, under the configured metric."""
        if self.distance == "dtw":
            return np.asarray(dtw_distance_vec_multich(a, B))
        return np.asarray(np.linalg.norm(B.reshape(len(B), -1) - a.reshape(-1), axis=1))

    def name(self) -> str:
        """Return the metric name.

        Returns
        -------
        str
            'stability'. compute returns a dict keyed by
            stability_variance and stability_lipschitz_local.
        """
        return "stability"

    def compute(
        self,
        X: np.ndarray,
        X_cf: np.ndarray,
        perturbed_inputs: Sequence[np.ndarray] | None = None,
        cf_sets: Sequence[Sequence[np.ndarray | None]] | None = None,
        **kwargs,
    ) -> dict[str, float]:
        """Compute perturbation-based stability.

        Parameters
        ----------
        X : np.ndarray
            Original queries of shape (M, ...).
        X_cf : np.ndarray
            Counterfactuals of the unperturbed queries, shape (M, ...).
        perturbed_inputs : sequence of np.ndarray
            perturbed_inputs[i] holds the perturbed copies of X[i].
        cf_sets : sequence of np.ndarray
            cf_sets[i] holds the counterfactuals generated from
            perturbed_inputs[i]. Entries may be None where generation failed;
            those copies are skipped.
        **kwargs
            Additional keyword arguments (unused).

        Returns
        -------
        dict of str to float
            stability_variance and stability_lipschitz_local, both nan when no
            usable perturbation was supplied.

        Raises
        ------
        ValueError
            If perturbed_inputs or cf_sets is missing, or their lengths do not match
            X.
        """
        X = ensure_array(X)
        X_cf = ensure_array(X_cf)

        if perturbed_inputs is None or cf_sets is None:
            raise ValueError(
                "PerturbationStability requires 'perturbed_inputs' and 'cf_sets'; these come "
                "from re-running the explainer on perturbed queries"
            )
        if len(perturbed_inputs) != len(X) or len(cf_sets) != len(X):
            raise ValueError(
                f"perturbed_inputs ({len(perturbed_inputs)}) and cf_sets ({len(cf_sets)}) must "
                f"each have one entry per instance ({len(X)})"
            )

        variances: list[float] = []
        ratios: list[float] = []

        for i in range(len(X)):
            base_x = np.asarray(X[i])
            base_cf = np.asarray(X_cf[i])

            usable = [
                (np.asarray(px), np.asarray(pc))
                # strict: a mismatch here means the caller lost track of which
                # counterfactual came from which perturbed copy
                for px, pc in zip(perturbed_inputs[i], cf_sets[i], strict=True)
                if pc is not None
            ]
            if not usable:
                continue

            in_stack = np.stack([px for px, _ in usable])
            cf_stack = np.stack([pc for _, pc in usable])

            d_in = self._dist(base_x, in_stack)
            d_out = self._dist(base_cf, cf_stack)
            ratios.extend((d_out / np.maximum(d_in, self.eps)).tolist())

            # Scale the counterfactual spread by the input spread, so the number stays
            # comparable across datasets with different amplitudes. The centroid is the
            # pointwise mean in both metrics; only the distances to it change.
            cf_spread = float(np.mean(self._dist(cf_stack.mean(axis=0), cf_stack)))
            in_spread = float(np.mean(self._dist(in_stack.mean(axis=0), in_stack)))
            variances.append(cf_spread / max(in_spread, self.eps))

        if not ratios:
            return {
                "stability_variance": float("nan"),
                "stability_lipschitz_local": float("nan"),
            }

        def summarize(values: list[float]) -> float:
            return float(np.mean(values) if self.aggregate == "mean" else np.percentile(values, 95))

        return {
            "stability_variance": summarize(variances) if variances else float("nan"),
            "stability_lipschitz_local": summarize(ratios),
        }
