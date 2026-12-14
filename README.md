# Conditional GFlowNet

```
cond_gfn/
    README.md
    pyproject.toml
    .gitignore

    configs/
        default.yaml
        experiments/
            fixed_order_tb.yaml
            random_order_db.yaml
            random_permutation_tb.yaml
            stochastic_assignment.yaml

    src/
        cond_gfn/
            __init__.py
            run.py

            data/
                examples.py
                conditioning.py

            tasks/
                base.py
                spin_assignment.py
                molecule_generation.py

            rewards/
                spin_reward.py
                molecule_reward.py

            environments/
                base.py
                deterministic.py
                stochastic.py

            ordering/
                fixed.py
                random_site.py
                random_permutation.py

            encoders/
                base.py
                spin_encoder.py
                molecule_encoder.py

            models/
                ffn.py
                conditional_ffn.py
                fno.py
                heads.py

            policies/
                forward.py
                backward.py

            dynamics/
                known.py
                learned.py

            gfn/
                trajectories.py
                sampling.py
                flow_estimator.py
                losses/
                    trajectory_balance.py
                    detailed_balance.py
                    stochastic_balance.py

            training/
                trainer.py
                evaluation.py
                checkpoints.py

            tracking/
                run_logger.py
                collect_metrics.py

            setup/
                build_experiment.py
                validate_config.py

    scripts/
        train.py
        evaluate.py
        collect_results.py

    tests/
        test_task_contract.py
        test_model_contract.py
        test_ordering.py
        test_forward_backward_probabilities.py
        test_sampling.py
        test_losses.py
        test_stochastic_transitions.py
        test_checkpoint_resume.py

    data/
        raw/
        processed/

    runs/
        run_id/
            config.yaml
            metadata.json
            metrics.jsonl
            summary.json
            checkpoints/
            samples/
            figures/
```


## Install and run

Use Python 3.10 or newer. Run these commands from this project folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m cond_gfn.run verify
python scripts/train.py --config configs/experiments/fixed_order_tb.yaml
```

On Windows, activate with `.venv\Scripts\activate` instead. For a short run or a
single backbone:

```bash
python scripts/train.py --steps 10 --seeds 7
python scripts/train.py --steps 10 --seeds 7 --backbones conditional_ffn
python scripts/train.py --steps 10 --seeds 7 --backbones fno
```

The `cond-gfn` command also supports `train`, `evaluate`, `collect`, and `verify`.
To launch from another folder, pass `--project-root /path/to/cond_gfn`.
Dependencies are declared in `pyproject.toml`; exact installed versions and the
Git revision, when available, are saved with every run. No machine-specific paths
are embedded in the source. The comparison intentionally remains CPU-only.

## What moved where

| Original component | New location |
|---|---|
| `reward_family` | `data/conditioning.py` |
| `BatchStream`, `all_configurations` | `data/examples.py` |
| `log_reward` | `rewards/spin_reward.py` |
| `input_features` | `encoders/spin_encoder.py` |
| `SpectralConv1d`, neural layers of `OperatorGFN` | `models/fno.py` and `models/heads.py` |
| `ConditionalMLP`, parameter matching | `models/conditional_ffn.py` |
| Original model calling convention | `policies/forward.py` |
| Site sequence and legal spin updates | `ordering/fixed.py`, `tasks/spin_assignment.py` |
| `trajectory_log_prob`, `sample` | `gfn/sampling.py` |
| Trajectory-balance residual | `gfn/losses/trajectory_balance.py` |
| `training_step`, paired/equal-time loop | `training/trainer.py` |
| Exact evaluation, sampling benchmark, distribution export, SVG | `training/evaluation.py` |
| Original checker | `training/evaluation.py::verify_ising` |
| CLI and configuration loading | `run.py`, `setup/` |

## Minimal component contracts

* A context batch is `fields [batch, sites]` and `couplings [batch]`.
* A task state is `spins [batch, sites]` and `known_mask [batch, sites]`.
  Unassigned spins are zero; assigned spins are -1 or +1. Task assignment updates
  those tensors in place and rejects reassigning a known site.
* The encoder returns `[batch, 6, sites]`: fields, couplings, partial spins,
  known mask, sine position, and cosine position. Callers must mask hidden spins.
* A backbone receives encoded features and returns `logits [batch, sites, 2]`
  plus `log_normalizer [batch]`. Action 0 means -1; action 1 means +1.
* The policy combines an encoder and backbone. Its adapter selects the current
  site's two logits; both values are legal for this task.
* An ordering function returns the same deterministic permutation of site indices
  for generation and scoring. The implemented order is `0, 1, ..., sites - 1`.
* A log-reward function receives terminal spins and context, returning `[batch]`.
* A scored trajectory carries terminal states, log PF, log PB, and empty-state
  log Z. The loss consumes that container and terminal log rewards.

The FNO and MLP retain their original layer names, initialization, six input
channels, and output arithmetic. Their raw state dictionaries are available at
`policy.backbone.state_dict()`. The policy wrapper adds a `backbone.` prefix in
new whole-policy checkpoints. The normalizer is read at the empty prefix, exactly
as before; intermediate normalizer outputs are not used as state flows.

## Training and comparisons

Defaults retain the original seeds, independent context RNGs, uniform terminal
training examples, parameter-matching search, Adam settings, gradient clipping,
five warmup updates on copied models, alternating execution order, held-out exact
TV/KL evaluation, and sequential sampling benchmark. Generation does not enumerate
states or evaluate rewards. Enumeration is used only for exact evaluation.

With both backbones enabled, they receive identical minibatches. After equal-step
training, the slower model's measured training time defines the common budget.
Each model continues its own replayed stream until reaching that budget. One full
optimizer step may overshoot it; measured times are saved. Set `training.equal_time`
to `false` for equal-step training only. With one model, no extension is needed.

Measured training time includes reward, forward, backward, clipping, and Adam;
it excludes batch creation, warmup, evaluation, and serialization. Separate wall
and exact-evaluation times are saved. Timing values can differ across machines
and this refactor adds small Python coordination costs; it is not FLOP matching.

## Outputs

The delivered `runs/` folder is empty. Each actual run creates a unique folder per
seed with these outputs:

| File or directory | Contents |
|---|---|
| `config.yaml` | Fully resolved configuration |
| `metadata.json` | Software/device information, Git status, timing definition, MLP widths |
| `metrics.jsonl` | Append-only scalar records: step, split, metric, value, elapsed seconds |
| `summary.json` | Flat per-run metrics for collection |
| `comparison.json` | Equal-step/final metrics, per-context metrics, histories, throughput |
| `contexts.json` | Exact training and held-out contexts |
| `checkpoints/` | Per-backbone equal-step and final checkpoints |
| `samples/` | Generated samples and exact distribution CSV for the first held-out context |
| `figures/` | SVG of TV against updates and training time |

Checkpoints contain model, optimizer, minibatch position, RNG states, step, timing,
and configuration. The stream restores its original SHA-256 digest by replaying
the cheap minibatch generator. Low-level restoration functions are provided;
automatic resumption of the full paired comparison is not implemented. Load only
trusted checkpoints because Python RNG state requires pickle-compatible loading.

Evaluate a checkpoint using its saved configuration and original held-out data:

```bash
python scripts/evaluate.py --checkpoint runs/RUN_ID/checkpoints/fno_final.pt
python scripts/collect_results.py
```

Collection writes `runs/summary.csv` and numeric mean/sample-standard-deviation
statistics to `runs/summary.json`. Collect comparable configurations together;
the collector does not group different experiment settings automatically.

## Extension starters

All files in `dynamics/` and `environments/`, the unconditional `models/ffn.py`,
and `rewards/molecule_reward.py` contain only documented TODO function shells.
Molecule tasks/encoders, random ordering, detailed balance, intermediate state
flows, and stochastic balance also remain TODOs. No stochastic-environment policy
or transition implementation has been added. Current deterministic transitions
live directly in the spin task; environment wrappers are future extension points.

The three non-fixed experiment YAMLs are intentionally non-runnable examples.
Configuration validation rejects these choices before producing run artifacts.
To add an extension, implement its contract, register it in `build_experiment.py`,
and update `validate_config.py`. Keep special cases in those components, rather
than adding task-specific branches throughout the trainer.

Random-site selection requires consistent forward/backward ordering probabilities.
PB = 1 requires a unique predecessor, such as a fixed or episode-conditioned order.
Detailed balance requires a state-flow estimator. Stochastic transitions require
a dynamics-aware objective, not simply the current deterministic balance loss.

All eight files in `tests/` are deliberately blank. The executable `verify`
command retains the supplied fairness/mathematical checks and also checks batch
stream continuation. Raw/processed data directories are reserved for future
datasets; this Ising case generates its contexts in memory. Empty directories
are included in the ZIP; Git does not track empty directories, and runtime code
creates output folders as needed.

## Migration validation

Validated against both supplied original files on CPU: exact parameter
initialization, matching hidden widths, generated contexts, minibatch values and
SHA-256 digests, trajectory scores, seeded samples, evaluation metrics, and one
Adam update all match. A temporary two-step paired run also checked equal-time
extension, checkpoint restoration, standalone evaluation, result collection,
sample/figure exports, and rejection of unfinished experiment configurations.
Those temporary validation outputs are not included in this project.
