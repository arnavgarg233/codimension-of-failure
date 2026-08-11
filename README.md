# Failure Location in a Glass Is Readable at the Codimension of the Shear Band

This project measures where a two-dimensional athermal quasistatic glass will fail. Its undeformed structure gives no usable pointwise signal, but the same field predicts the failure location once read along a candidate plane.

## Headline results

- Over `30` parent glasses the plane read reaches Spearman rho `+0.238509`, the pointwise read `+0.032827`.
- The plane minus matched-volume blob contrast is `+0.133241`, `[+0.059246, +0.210179]`, positive in `24` of `30`.
- On `30` fresh glasses, editing the higher-scoring plane cuts median absolute placement error by `2.7395` diameters, `p = 0.0014935`.

## Install and reproduce

Install CPython `3.13.14` and the libraries pinned in `pyproject.toml`.

```bash
./reproduce.sh all
```

## Outputs

The replay recomputes the `173` frozen values and runs the self-audit: `0` digest mismatches, `0` unclassified files.

## Repository map

- `src/codimension/`: engine, instruments, selectors, estimators
- `scripts/` and `producers/`: drivers and number producers
- `verify/` and `data/`: frozen values and banked inputs
- `tests/`: automated checks
- `results/`: retained producer outputs and receipts

## License

Released under the [MIT License](LICENSE); the banked data remains under CC BY 4.0, as recorded in [`CITATION.cff`](CITATION.cff).
