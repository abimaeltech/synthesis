# Synthesis

[Português](README.md) · [Data and tasks](docs/data.md) · [Model and distributed training](docs/model.md) · [Teacher](docs/teacher.md) · [LoRA](docs/lora.md)

Does generating more examples for categories with higher validation error improve generalization at a fixed training budget? Synthesis runs paired experiments on a small causal Transformer trained from scratch. The CPU demonstration works offline after installation. It requires no keys or downloaded weights.

## Quick start

Use Python 3.12 from a fresh clone. On Linux, you can first install the CPU wheel with `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu` inside the virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
synthesis doctor
synthesis demo --profile cpu --seed 42 --output runs/demo
synthesis predict --run runs/demo --prompt "Quanto é 12 + 7?"
synthesis compare --config configs/comparison.yaml --output runs/comparison
python -m pytest -q
```

The demo spends 6,144 supervised tokens. In one ARM64 CPU run its exact-match macro accuracy rose from 0% to 15.74% on 108 test prompts, with all correct answers in the comparison task. The prompt above produced `15` instead of `19`. This small run checks the training pipeline. It cannot establish arithmetic or general language ability.

## What the experiment measures

- Local rules generate Brazilian Portuguese addition, number comparison and digit reversal problems in three difficulty bands. A hash of the task and canonical operands determines the split before wording is chosen. Descendants stay together. A fourth wording is reserved for a separate evaluation using the same test operands.
- Both policies start from one warm checkpoint per seed. Uniform sampling divides the requested count equally. Adaptive sampling normalizes `(errors + 1) / (n + 2)` per validation category and mixes in 20% uniform probability. Each round replays up to 25% previous examples in the combined dataset.
- The research configuration spends 32,768 supervised tokens per policy and seed. It records actual input tokens and optimizer steps separately. Validation macro accuracy selects a checkpoint, breaking ties by lower loss and then earlier round. Test prompts enter only after selection. Predictions are generated from the prompt alone. Exact match uses NFC normalization and strips outer whitespace.
- Compare accuracy, loss, sample counts, paired differences in percentage points and sample standard deviations across seeds 42, 43 and 44. Across three seeds, [measured test accuracy](docs/results.md) averaged 15.90% for adaptive sampling and 15.64% for uniform sampling. The paired difference was +0.26 percentage points with a sample standard deviation of 2.07 points. The evidence is inconclusive. Results are specific to these short structured tasks.
- Read `report.md`, `results.json` and `manifest.json` under the output directory. The manifest includes versions, code revision and hashes. Continue an interrupted job with `synthesis resume --run runs/comparison` in the same environment. Use an empty output directory for a new run.

## Components

Run `synthesis --help` for commands. The following example covers individual data and training stages.

```bash
synthesis generate --split train --per-group 16 --output runs/raw
synthesis validate --input runs/raw/approved.jsonl --output runs/checked
synthesis train --input runs/checked/approved.jsonl --config configs/ci.yaml --output runs/student
synthesis generate --split test --per-group 4 --output runs/holdout
synthesis evaluate --run runs/student --input runs/holdout/approved.jsonl
synthesis export --input runs/checked/approved.jsonl --output runs/messages.jsonl
```

Repeat the same generation command to reuse verified shards. Use `import` with declared provenance for authorized data. Unknown tasks require human review. The example tasks accept a bounded grammar. To add a task, register its generator, canonicalization, answer function, templates and metric in [tasks.py](src/synthesis/tasks.py). Include independent correctness and split tests.

The optional `teacher` command supports local chat completions for instruction generation, variations and verified distillation. External traffic requires explicit opt-in and public rule-based seeds. Shut down the teacher before training on the same GPU. Keep private data and unlicensed outputs out of source control.

| Status | Scope |
| --- | --- |
| Tested locally | CPU experiment, checkpoint recovery, two-process Gloo on one machine, mock HTTP service and PEFT LoRA training on a tiny local random model |
| Implemented, pending infrastructure | Single NVIDIA GPU, mixed precision, GPU LoRA, multi-node NCCL and live vLLM |
| Planned | QLoRA, FSDP, Slurm and a web dashboard |

The conservative single-GPU configuration is [rtx3090.yaml](configs/rtx3090.yaml). Use `torchrun` with profile `cluster` on a shared filesystem. The [hardware guide](docs/model.md) includes launch commands. Install `.[dev,lora]` for optional fine-tuning with a local model. Device kernels and distributed reduction order can affect results.

See [contribution guidelines](CONTRIBUTING.md) and the [Apache-2.0 license](LICENSE). Third-party models, data and dependencies retain their own terms.
