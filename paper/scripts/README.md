# Preprint scripts

The library's maintenance tooling moved to [`tools/`](../../tools/README.md).

`benchmark/` contains the preprint benchmark: data loaders, scoring, metrics,
verification and the preprint figure and tables. From the repository root,
`make benchmark-verify` recomputes the metrics from the saved predictions and
`make preprint` rebuilds the preprint. See the
[benchmark README](benchmark/README.md) for re-scoring from the raw data.
