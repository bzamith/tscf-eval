# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This library is part of the paper: **TSCFEval: A Model-Agnostic Framework for Evaluating Time Series Classification Counterfactuals**, accepted at the XAI World Conference 2026 (Fortaleza, Ceará, Brazil). Published in *Explainable Artificial Intelligence. xAI 2026. Communications in Computer and Information Science. Springer, Cham*.

## [1.3.0] - 2026-12-07

### Fixed

- `tscf_eval.__version__` still reported `1.2.0` in release 1.2.1; it now matches the package version.

### Changed

- **`NativeGuide` ends a walk that never flips the prediction on the guide itself.** With `method="blend"`, reaching `beta = 1` without a flip used to return the last weighted-DBA candidate. That candidate is not the guide: weighted DBA with weights `(0, 1)` returns a DTW-warped series that can be far from it, so such walks were reported as invalid counterfactuals. They now return an exact copy of the guide, labelled with the class the model predicts for it, as in the original method ("until the output becomes the guide").
This applies to `explain` and `explain_k`. If the model still predicts the original class for the guide, nothing is forced and the last candidate is returned (invalid), and the global-mean fallback used when the reference set has no unlike neighbors keeps its previous behavior. The window variants (`ng`, `cam`, `dtw_dba`) already ended on the guide, because the final window covers the whole series, so their results do not change. Results of `blend` generated before this change are not comparable for every walk that ended without a flip (those with `beta = 1` and an invalid counterfactual).

## [1.2.1] - 2026-11-29

### Fixed

- **`SETS` raised `ValueError` with newer `aeon` versions**: newer releases return shapelet
  tuples with more than 7 fields, so unpacking exactly 7 values failed. Only the first 7
  fields, which are unchanged across versions, are now used.

## [1.2.0] - 2026-09-07

### Changed

- **`CounterfactualHardness`, `Connectedness` and `PerturbationStability` now use DTW by
  default**, via a `distance` parameter accepting `"euclidean"` or `"dtw"`. 

  **This changes the values all three metrics return.** Results computed with 1.1.0 are not
  comparable with 1.2.0 unless `distance="euclidean"` is passed explicitly.

## [1.1.0] - 2026-09-03

### Fixed

- **`Controllability` always scored 0 for non-integer class labels**: the original and
  counterfactual predictions were coerced with `int()`, so the revert check compared an
  integer against the estimator's actual label dtype (e.g. the `'1'`/`'2'` strings that
  `aeon` and the UCR archive use) and never matched. Labels are now compared in the dtype
  the estimator returns.

### Added

- **Instance-hardness metric**:
  - `CounterfactualHardness`: instance hardness of the region a counterfactual lands in,
    aggregated from the hardness of its k nearest training instances. Complements
    `Robustness`, which characterises the query-to-counterfactual *mapping* rather than
    *where the counterfactual ends up*. Supports a `relative` mode reporting the shift
    against the query's own region, and `mean`/`max` aggregation.

- **Connectedness metric**:
  - `Connectedness`: fraction of counterfactuals linked to the training data by a
    continuous path, via an epsilon-neighbourhood graph whose radius is derived from the
    training data's own nearest-neighbour distances. Stricter than `Plausibility`, which
    scores each counterfactual in isolation (Laugel et al., 2019).

- **Perturbation-based stability metric**:
  - `PerturbationStability`: measures how far a counterfactual moves when *its own* query
    is perturbed, reporting `stability_variance` and `stability_lipschitz_local`. Unlike
    `Robustness`, which compares counterfactuals of different neighbouring instances, this
    isolates explainer sensitivity from neighbourhood heterogeneity. Requires the caller to
    supply counterfactuals regenerated from perturbed inputs.

### Notes

- All three metrics are additive; existing code and results are unaffected.
- `CounterfactualHardness` and `Connectedness` are computable from stored counterfactuals.
  `PerturbationStability` requires re-running the explainer on perturbed inputs, which
  multiplies generation cost by the number of perturbations.

## [1.0.0] - 2026-03-06

Initial release of TSCFEval.

### Added

- **Counterfactual Explainers** (7 methods):
  - `COMTE`: Counterfactual Multivariate Time-series Explanations using greedy
    channel substitution (Ates et al., 2021)
  - `NativeGuide`: Instance-based counterfactual explanations using nearest
    unlike neighbor guidance (Delaney et al., 2021)
  - `TSEvo`: Multi-objective evolutionary optimization using NSGA-II with
    three mutation strategies (Hollig et al., 2022)
  - `Glacier`: Gradient-based optimization with guided locally constrained
    proximity (Wang et al., 2024)
    constraints (Wang et al., 2021)
  - `SETS`: Shapelet-based counterfactual explanations using shapelet
    transformation (Bahri et al., 2022)
  - `CELS`: Contrastive Explanation for Time Series via Latent Space
    perturbation (Bahri et al., 2022)
  - `LatentCF`: Gradient-based optimization with importance-weighted proximity

- **Evaluation Metrics** (10 metrics in 6 quality dimensions):
  - Core Quality: `Validity`, `Proximity`, `Sparsity`
  - Distribution Alignment: `Plausibility`, `Diversity`
  - Structural Properties: `Contiguity`, `Composition`
  - Model Behavior: `Confidence`
  - Stability: `Robustness`
  - Computational Performance: `Efficiency`

- **Benchmarking Framework**:
  - `BenchmarkRunner` with three evaluation scenarios (single dataset/multiple
    methods, single dataset/multiple models, multiple datasets/fixed model)
  - `BenchmarkResults` container with filter, aggregate, and serialization
  - Confidence-stratified instance selection covering high- and low-confidence predictions
  - `ParetoAnalyzer` for multi-criteria dominance analysis
  - `WeightedScalarizer` for customizable metric aggregation with sensitivity analysis
  - `friedman_test` for statistical comparison across datasets

- **Data Loaders**:
  - `UCRLoader`: UCR Time Series Archive loader
  - `FileLoader`: CSV and Excel file loaders
  - `TSCData`: Immutable data container

[1.0.0]: https://github.com/bzamith/tscf-eval/releases/tag/v1.0.0
