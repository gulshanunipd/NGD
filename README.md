# GenNGD

Code for the inverse design of planar metamaterial cells with a chosen negative group delay between 2 and 4 GHz.
You give a centre frequency, a delay and a substrate. The program generates copper patterns, ranks them with a trained
surrogate and simulates the best ones with a full-wave solver.

## Install

Python 3.11 or newer:

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

`requirements.lock` lists the exact package versions used in development.

## Use

```bash
.venv/bin/gengnd simulate configs/design_nested_srr.yaml
.venv/bin/gengnd --help
```

The dataset and the trained models are not in this repository. Commands that check targets or generate designs, and the
dashboard, need them. The numbered scripts in `experiments/` create them; run them in order.

## Layout

| Folder | Contents |
|---|---|
| `src/gengnd` | solver, geometry, models, search, command line and dashboard |
| `experiments` | dataset, training and evaluation scripts |
| `configs` | example targets and designs |
| `commercial_check` | comparison of CST or HFSS exports with stored reference curves (curves not included) |
| `tests` | test suite: `.venv/bin/python -m pytest` |

Limits: normal incidence, electric field along y, infinite periodic array with a 12 mm period, one copper layer.
