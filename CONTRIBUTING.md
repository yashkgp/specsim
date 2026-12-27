# Contributing to specsim

## Set up a local checkout

Use Python 3.11 or 3.12. The test suite runs on a CPU. With uv installed, run

```sh
uv venv --python 3.11
uv pip install -e ".[dev]"
source .venv/bin/activate
ruff check .
mypy
pytest tests/unit tests/integration
specsim replay
```

Use a fresh checkout or an existing virtual environment. To use pip in an
activated environment, replace the first three lines with
`python -m pip install -e ".[dev]"`.

## Reproduce evidence

- `specsim replay` refits the L40S data bundled in the wheel. Compare the two
  fits on the same holdouts. See [VALIDATION.md](VALIDATION.md#reproduce-the-fit).
- `specsim validate` runs the checkout's validation suite. It fetches published
  traces into `~/.specsim/cache` or `$SPECSIM_CACHE`. Tests that cannot fetch
  the traces report skips. Include the skip count when sharing a result.
- `specsim validate --golden path/to/directory` uses your copies of
  `acceptance.yaml` and `speedup.yaml`. Keep expected values and citations
  together. Never commit downloaded traces.
- To regenerate the README figure, run
  `uv run --no-sync --with matplotlib python scripts/plot_holdout.py`.

## Try the profiler without renting a GPU

```sh
python -m specsim.profile --fake --device l40s --db /tmp/specsim-demo.db \
  --budget-usd 1 --hourly-usd 1
```

The fake backend exercises collection and fitting with synthetic timings.
Keep these files out of the measured data directory. For a real GPU
contribution, open an issue first with the proposed model, device, engine
version, precision, clock settings and holdout grid. Check database notes
for local paths, account identifiers and secrets before sharing. The AWS
scripts create billable infrastructure.

## Send a change

A useful first task is to extend the refusal tests with an unsupported
combination of model, proposer and workload. Include the smallest command
that reproduces the problem and a regression test. For a model change, show
the original and revised error on the same data, identify any excluded rows,
and distinguish simulation from measurement. Cite new constants in
[CITATIONS.md](CITATIONS.md).
