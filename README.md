# Predicting and relocating shear-band position from undeformed structure in a model glass

*Under review*

<p align="center"><img src="results/figures/readme_fig1.png" width="60%" alt="The structural field read on a plane predicts where the shear band forms; a point or blob read does not"></p>

We measure where a two-dimensional athermal quasistatic glass will fail. Its undeformed structure gives no usable pointwise signal, but the same field predicts the failure location once read along a candidate plane.

## Results

- Over `30` parent glasses the plane read reaches Spearman rho `+0.238509`, the pointwise read `+0.032827`.
- The plane minus matched-volume blob contrast is `+0.133241`, `[+0.059246, +0.210179]`, positive in `24` of `30`.
- On `30` fresh glasses, editing the higher-scoring plane cuts median absolute placement error by `2.7395` diameters, `p = 0.0014935`.

## Install and reproduce

Install CPython `3.13.14` and the libraries pinned in `pyproject.toml`.

```bash
./reproduce.sh all
```

The replay recomputes the `173` frozen values and runs the self-audit: `0` digest mismatches, `0` unclassified files.

## Repository layout

- `src/codimension/`: engine, instruments, selectors, estimators
- `scripts/` and `producers/`: drivers and number producers
- `verify/` and `data/`: frozen values and banked inputs
- `tests/`: automated checks
- `results/`: retained producer outputs and receipts

## License

MIT, see [LICENSE](LICENSE). The banked data are under CC BY 4.0, as recorded in [`CITATION.cff`](CITATION.cff).
