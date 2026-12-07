"""NativeGuide returns the guide itself when no step of the walk flips the prediction.

The toy classifiers below make the situation exact: one of them predicts the guide as the
other class but never flips on any intermediate candidate, so any result that is not the
guide shows up directly.
"""

from __future__ import annotations

import numpy as np
import pytest

from tscf_eval.counterfactuals import NativeGuide

LENGTH = 40
METHODS = ["blend", "ng", "cam", "dtw_dba"]


class ExactRowClassifier:
    """Class 1 only for series equal to one of ``ones``; class 0 for everything else."""

    classes_ = np.array([0, 1])

    def __init__(self, ones: np.ndarray) -> None:
        self.ones = np.asarray(ones, dtype=float)
        self.always_base = False

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        proba = np.zeros((len(X), 2))
        proba[:, 0] = 1.0
        if self.always_base:
            return proba
        for i, row in enumerate(X):
            if any(np.allclose(row, one, atol=1e-9, rtol=0.0) for one in self.ones):
                proba[i] = (0.0, 1.0)
        return proba


class MeanThresholdClassifier:
    """Class 1 when the mean of the series exceeds 0.5, so a blend flips before the end."""

    classes_ = np.array([0, 1])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        means = np.asarray(X, dtype=float).reshape(len(X), -1).mean(axis=1)
        high = np.clip((means - 0.5) / 4.0 + 0.5, 0.0, 1.0)
        return np.column_stack([1.0 - high, high])


def _reference(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Three class-0 series around 0 and three class-1 series around 3 (all distinct).

    The series are noisy on purpose: weighted DBA with weights (0, 1) only returns the guide
    for very regular inputs, and with realistic ones it ends away from it.
    """
    low = rng.normal(0.0, 1.0, (3, LENGTH))
    high = 3.0 + rng.normal(0.0, 1.0, (3, LENGTH))
    return np.vstack([low, high]), np.array([0, 0, 0, 1, 1, 1])


def _make(method: str, model, X_ref: np.ndarray, y_ref: np.ndarray, **kwargs) -> NativeGuide:
    if method == "cam":
        kwargs["cam_importance_fn"] = lambda series, _label: np.ones(series.shape[-1])
    if method == "dtw_dba":
        kwargs.setdefault("k_unlike", 1)
    return NativeGuide(model=model, data=(X_ref, y_ref), method=method, **kwargs)


@pytest.fixture
def setup(rng: np.random.Generator):
    X_ref, y_ref = _reference(rng)
    query = rng.normal(0.0, 1.0, LENGTH)
    return X_ref, y_ref, query


def _nearest_high(X_ref: np.ndarray, query: np.ndarray) -> np.ndarray:
    high = X_ref[3:]
    return high[np.argmin(np.linalg.norm(high - query, axis=1))]


@pytest.mark.parametrize("method", METHODS)
def test_no_flip_before_the_end_returns_the_exact_guide(method: str, setup) -> None:
    X_ref, y_ref, query = setup
    model = ExactRowClassifier(ones=X_ref[3:])
    ng = _make(method, model, X_ref, y_ref)
    if method == "dtw_dba":
        # The guide of this method is the DBA barycenter, which is not a reference row, so the
        # toy classifier is told to predict that exact series as class 1.
        guide, _ = ng._build_dba_guide(query, 0)
        model.ones = np.vstack([model.ones, guide])
    else:
        guide = _nearest_high(X_ref, query)

    cf, label, meta = ng.explain(query, y_pred=0)

    np.testing.assert_array_equal(cf, guide)
    assert cf.shape == query.shape and cf.dtype == query.dtype
    assert cf is not guide and not np.shares_memory(cf, X_ref)
    assert label == 1
    if method in ("blend", "dtw_dba"):
        # dtw_dba uses the window walk here, so only blend reports a beta.
        assert meta["beta"] == (1.0 if method == "blend" else None)
    if method in ("ng", "cam", "dtw_dba"):
        assert meta["window_start"] == 0 and meta["window_len"] == LENGTH


@pytest.mark.parametrize("method", METHODS)
def test_flip_before_the_end_is_unchanged(method: str, setup) -> None:
    X_ref, y_ref, query = setup
    ng = _make(method, MeanThresholdClassifier(), X_ref, y_ref)

    cf, label, meta = ng.explain(query, y_pred=0)

    guide = _nearest_high(X_ref, query)
    assert label == 1
    assert not np.array_equal(cf, guide)
    if method == "blend":
        assert 0.0 < meta["beta"] < 1.0
    else:
        assert 0 < meta["window_len"] < LENGTH


def test_blend_uses_the_exact_guide_not_the_dba_output(setup) -> None:
    """Weighted DBA with weights (0, 1) is not the guide; the result must not be that output."""
    from tscf_eval.counterfactuals.utils import weighted_dba_multich

    X_ref, y_ref, query = setup
    guide = _nearest_high(X_ref, query)
    assert not np.allclose(weighted_dba_multich(query, guide, 1.0), guide, atol=1e-9)

    model = ExactRowClassifier(ones=X_ref[3:])
    cf, _label, _meta = _make("blend", model, X_ref, y_ref).explain(query, y_pred=0)

    np.testing.assert_array_equal(cf, guide)


@pytest.mark.parametrize("method", METHODS)
def test_guide_still_predicted_as_base_is_not_forced(method: str, setup) -> None:
    X_ref, y_ref, query = setup
    model = ExactRowClassifier(ones=X_ref[3:])
    ng = _make(method, model, X_ref, y_ref)  # reference predictions are taken here
    model.always_base = True  # from now on even the guide is predicted as the base class

    cf, label, _meta = ng.explain(query, y_pred=0)

    assert label == 0  # invalid counterfactual, as before
    if method == "blend":
        guide = _nearest_high(X_ref, query)
        assert not np.array_equal(cf, guide)


def test_blend_without_unlike_neighbors_keeps_the_last_candidate(setup) -> None:
    """The global-mean guide of the no-unlike-neighbors case does not get the fallback."""
    X_ref, y_ref, query = setup
    model = ExactRowClassifier(ones=np.empty((0, LENGTH)))  # every reference row is class 0
    ng = _make("blend", model, X_ref, y_ref)

    with pytest.warns(UserWarning, match="No unlike neighbors"):
        cf, label, _meta = ng.explain(query, y_pred=0)

    assert label == 0
    assert not np.array_equal(cf, X_ref.mean(axis=0))


def test_explain_k_ends_each_walk_on_its_own_guide(setup) -> None:
    X_ref, y_ref, query = setup
    model = ExactRowClassifier(ones=X_ref[3:])
    ng = _make("blend", model, X_ref, y_ref)

    cfs, labels, _metas = ng.explain_k(query, k=3, y_pred=0)

    assert labels.tolist() == [1, 1, 1]
    distances = np.linalg.norm(X_ref[3:] - query, axis=1)
    expected = X_ref[3:][np.argsort(distances)]
    # Neighbours are ranked by DTW, so compare as sets of exact rows.
    for cf in cfs:
        assert any(np.array_equal(cf, row) for row in expected)
    assert len({tuple(cf) for cf in cfs}) == 3
