# logos-experiments

Tracked, falsifiable experiments for the LOGOS cognitive architecture.

**Code lives here; knowledge lives in the vault.** Specs, plans, decision records,
and verdict narratives stay in the vault (docs only — no code in the vault, ever).
This repo holds everything executable: harnesses, eval gates, frozen fixtures, and
run outputs worth keeping.

## Structure — one directory per experiment

```
logos-experiments/
├── <experiment-name>/
│   ├── README.md          # question, verdict status, pointer to the vault spec
│   ├── goal.yaml          # falsifiable success criteria (eval-gate schema)
│   ├── pyproject.toml     # per-experiment env (uv) — experiments do not share deps
│   ├── harness/           # runners, builders, simulators
│   ├── eval/              # metrics.py :: compute_metrics(snapshot) -> [METRIC] k=v
│   ├── fixtures/          # frozen inputs (the graded run never reads live state)
│   └── workspace/         # run outputs (run_<ts>.json; large artifacts gitignored)
└── README.md              # this file
```

## Conventions

- **Self-contained experiments.** Each experiment directory carries its own
  environment (`uv` — per-experiment `pyproject.toml`/lockfile), fixtures, and
  docs pointer. Experiments may pin any service repo (hermes, logos-foundry) as
  a dependency; service repos never depend on this repo.
- **Frozen fixtures, replayable runs.** The graded run reads checked-in fixtures
  (`--replay` default, $0, deterministic); live pulls are smoke-only. Databases
  are wiped constantly during dev — reproducibility comes from reseed-from-corpus,
  never from preserved state.
- **Falsifiable gates.** Every experiment has a `goal.yaml` with success criteria
  the eval emits as `[METRIC] key=value`. A verdict is recorded in the vault
  journal — including "necessary but not sufficient" caveats where production
  integration tests gate promotion.
- **Non-mutation.** Harnesses are read-only against live systems; a post-run
  assert verifies nothing changed.
- **Tracking.** Work in this repo gets a ticket in this repo (one PR per ticket,
  branch `<type>/<repo><ticket>-<desc>`). Cross-repo efforts hang off an epic in
  `logos`.

## Experiments

| Experiment | Question | Status |
|---|---|---|
| [Selective retention](selective-retention-20261231/README.md) | Which peripheral observations survive a four-slot limit? | The filter lost the first of two interruptions. |
| [Trained attention](trained-attention-20261231/README.md) | Can practice improve which body gets a read? | Longer practice tied a range-change rule. |
| [Learned transitions](learned-transitions-20261231/README.md) | Can a predictably wrong source help forecast the next state? | Yes for the binary trials. The starting state remained a challenge. |
| [Contextual transitions](contextual-transitions-20261231/README.md) | Can a reader revise one interpretation while keeping another? | The trained reader adapted sooner. Filtering by state led later. |
| [Source recognition](source-recognition-20261231/README.md) | Can a reader link range scans to silhouettes? | Learned calibration tied known geometry. |
| `naming-driven-typing/` | Does a catalog-aware LLM naming pass beat the embedding wall for emergent typing? | Planned — spec at vault `10-projects/LOGOS/sophia/plans/naming-driven-typing/`, epic c-daly/logos#553 |

## Replay the Sophia studies

The five synthetic studies above came from [workspace PR #27](https://github.com/c-daly/logos-workspace/pull/27).
Their original protocol, training and capture revisions refer to that repository.
The nine recorded runs include the failures and controls. Each study has its
own Python 3.12 environment. The following checks use saved observations and
need no live services. Run from the repository root with Bash and uv.

```bash
set -eu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for study in selective-retention trained-attention learned-transitions contextual-transitions source-recognition; do
  (
    cd "$study-20261231"
    uv sync --locked
    if [ "$study" = contextual-transitions ]; then
      export PYTHONPATH="$PWD/../learned-transitions-20261231"
    fi
    for run in run-*; do
      (cd "$run" && sha256sum -c SHA256SUMS)
    done
    .venv/bin/python -B -m unittest discover
  )
done
```

Open each `report.html` locally to inspect individual decisions. To run
the commands in a study's README, activate its environment with
`source .venv/bin/activate`. The contextual study uses models and helpers
from the learned transitions directory. Fresh attention runs also use
the retention probes. For new native observations, install the specified
Sophia checkout into that study's environment with
`uv pip install -e "$SOPHIA_SRC" pytest` and follow its capture instructions.
Keep new output separate from the recorded runs.
