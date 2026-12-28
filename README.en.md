<h1 align="center">
  <img src="docs/assets/synthesis.webp" alt="Synthesis" width="100%">
</h1>

<p align="center">
  <strong>Generate synthetic data, train a Transformer and measure what it learned.</strong><br>
  Run the experiment offline on a CPU after installation, without keys or pretrained weights.
</p>

<p align="center">
  <a href="pyproject.toml"><img src="docs/assets/stack.svg" alt="Python 3.11 to 3.13 · PyTorch 2.8.0 · Apache 2.0" width="436"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#protocol">Protocol</a> &nbsp;·&nbsp;
  <a href="#guides">Guides</a> &nbsp;·&nbsp;
  <a href="README.md"><strong>Português</strong></a>
</p>

## Quick start

Synthesis compares two ways of choosing training examples for a language model. One policy samples evenly across categories. The other collects more examples in categories where the model makes more validation errors.

Use **Python 3.12** and seed 42 to run the full demo.

```bash
git clone https://github.com/abimaeltech/synthesis.git
cd synthesis
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
synthesis demo --profile cpu --seed 42 --output runs/demo
```

Open `runs/demo/report.md` in your editor to compare the initial and trained models. Choose an empty output directory for each new run.

<details>
<summary><strong>Linux, CUDA and environment checks</strong></summary>

On Linux without a GPU, you can install the CPU wheel before the editable installation.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

For CUDA, see the [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/). The `synthesis-research` distribution installs the `synthesis` command. Run `synthesis doctor` to check your environment.

</details>

<details>
<summary><strong>Measured demo output and inference</strong></summary>

On an ARM64 CPU with Python 3.12.13 and PyTorch 2.8.0, the 88,004-parameter model used 6,144 supervised tokens. Test loss fell from 5.681 to 1.911 nats per token. The demo reported these values for seed 42.

```json
{
  "seed": 42,
  "initial_macro": 0.0,
  "adaptive": {
    "test_macro": 0.1574074074074074,
    "tokens": 6144,
    "loss": 1.910971334460335
  }
}
```

The model answered 17 of 108 questions correctly, all in the comparison task. For the addition prompt below, it returned `15`. The correct answer is `19`.

```bash
synthesis predict --run runs/demo --prompt "Quanto é 12 + 7?"
synthesis evaluate --run runs/demo --input runs/demo/test/novel.jsonl
```

The output directory includes `best.pt` with weights, vocabulary and configuration, `results.json` with metrics and `manifest.json` with the environment, revision and hashes. Data lives under `warmup/`, `validation/`, `adaptive/round-*/` and `test/`.

</details>

## Results

**Does adaptive sampling improve generalization at a fixed training budget?** We tested both policies across three paired seeds. Each policy received 32,768 supervised tokens per seed. Each test set contained 648 operand groups, with two prompt formats per group.

<img src="docs/assets/paired-en.svg" width="100%" alt="Adaptive minus uniform macro accuracy. For seeds 42, 43 and 44, the differences were +2.62, −1.23 and −0.62 percentage points on standard prompts and +3.40, +0.62 and −0.62 on unseen prompts.">

On standard prompts, adaptive sampling averaged **15.90%** macro accuracy and uniform sampling averaged **15.64%**. The mean paired difference of +0.26 percentage points was small relative to the sample standard deviation of 2.07 points.

> [!NOTE]
> **The evidence is insufficient to favor either policy.** Almost all correct answers came from number comparison. Across both policies and all seeds, the selected models answered only two of 1,296 addition questions correctly and got no digit reversals right on standard prompts. These tasks cannot establish general language ability.

[Results by task and seed](docs/results.md) · [Research configuration](configs/comparison.yaml) · [Dataset card](docs/data.md)

To reproduce the comparison, run the following command and open `runs/comparison/report.md`.

```bash
synthesis compare --config configs/comparison.yaml --output runs/comparison
```

## Protocol

Each task has three difficulty levels and three standard Brazilian Portuguese prompt templates. A fourth template is reserved for testing.

| Task | Prompt | Answer | Difficulty varies by |
| --- | --- | :---: | --- |
| Addition | Quanto é 12 + 7? | `19` | Operand range |
| Comparison | Compare 48 e 26. | `>` | Operand range |
| Reversal | Inverta 012300. | `003210` | Sequence length |

```mermaid
flowchart TD
  G[Task and canonical operands] --> S{Hash split}
  S -->|Train| W[Verification and shared warmup]
  W --> U[Uniform]
  W --> A[Adaptive]
  S -->|Validation| V[Measure errors for each policy]
  U --> V
  A --> V
  V -->|Next round| R[Generate, filter and replay]
  R --> U
  R --> A
  V -->|Training complete| C[Freeze selected models]
  S -->|Held-out test| T[Standard and unseen prompts]
  C --> E[Evaluate and compare]
  T --> E
  classDef uniform fill:#AC9BFF,color:#0A1426,stroke:#7360C0
  classDef adaptive fill:#56E5CB,color:#0A1426,stroke:#228A79
  class U uniform
  class A adaptive
```

<details>
<summary><strong>How each policy chooses examples</strong></summary>

1. A hash of the task and canonical operands assigns the split before prompt generation. Paraphrases and descendants stay together. Both policies begin with the same model, optimizer and sampler state after warmup.
2. Uniform sampling divides requests evenly. Adaptive sampling computes `r = (errors + 1) / (n + 2)` per validation category. For K categories, the probability is `0.8 × r / sum(r) + 0.2 / K`. Largest-remainder allocation preserves the total with at least one slot per category. A seeded draw breaks ties.
3. Each round collects new training groups. Up to 25% of the combined training set comes from earlier rounds, sampled without replacement. Each seed and round has its own random stream. Both policies share draws for matching slots in each category.

</details>

<details>
<summary><strong>Budget, selection and evaluation</strong></summary>

- **Budget.** We count supervised answer and EOS tokens. The research configuration allocates 8,192 tokens for warmup and 8,192 per round for three rounds. Input tokens, steps and costs can differ. With `patience: 0`, the protocol spends the full budget. Positive patience requires both policies to stagnate before early stopping.
- **Selection.** Validation macro accuracy determines the best checkpoint, breaking ties by lower loss and then earlier round. Round zero is warmup. The report separates total tokens from tokens spent through the selected round. Test prompts enter only after selection.
- **Metrics.** The model generates from the prompt alone. Exact match uses NFC normalization and strips outer whitespace. Macro accuracy weights all nine categories equally. Loss uses the correct prefix and weights by token count. The report includes paired differences in percentage points and sample standard deviation across seeds.

</details>

## Guides

The detailed guides are in Brazilian Portuguese.

| Goal | Guide |
| --- | --- |
| Add a task, import data or evaluate human examples | [Data and verifiers](docs/data.md) |
| Generate instructions, vary prompts and distill answers | [Local teacher](docs/teacher.md) |
| Understand causal masking, resume training or use multiple nodes | [Model, GPU and DDP](docs/model.md) |
| Fine-tune a local model with Transformers and PEFT | [LoRA](docs/lora.md) |
| Check metrics, dispersion and data hashes | [Reference experiment](docs/results.md) |

<details>
<summary><strong>Run individual CLI stages</strong></summary>

```bash
synthesis generate --split train --seed 42 --per-group 16 --shard-size 48 --output runs/raw
synthesis validate --input runs/raw/approved.jsonl --output runs/checked
synthesis train --input runs/checked/approved.jsonl --config configs/ci.yaml --output runs/student
synthesis resume --run runs/student
synthesis generate --split test --seed 42 --per-group 4 --output runs/holdout
synthesis evaluate --run runs/student --input runs/holdout/approved.jsonl --output runs/eval.json
synthesis export --input runs/checked/approved.jsonl --output runs/messages.jsonl
```

- `train` uses `warm_tokens` on a fixed dataset and saves the last state. `demo --policy uniform` and `demo --policy adaptive` each run one policy. For inference after a comparison, try `--run runs/comparison/seed-42/adaptive`.
- Repeat the same generation command to reuse verified shards. Use `resume --run DIRECTORY` at the job root for training or comparison. Preserve the original code, dependencies, topology and files.
- Run `synthesis COMMAND --help` for options. The YAML loader validates fields, types and limits. The cooperative timeout `max_seconds` is checked between steps and stages. Generation, validation or evaluation in progress may exceed it. Check `stats.json` for deficits before adjusting sample and retry limits in a new directory.

</details>

<details>
<summary><strong>Audit quality, privacy and diversity</strong></summary>

Use `import` with declared provenance for authorized data. Unknown tasks require human review. Keep private examples and unlicensed outputs out of Git. The `teacher` command uses a separate chat completions service. External traffic requires explicit opt-in and public rule-based seeds. Shut down the teacher before training on the same GPU. The reference comparison uses local rules.

To add a task, register its generator, canonicalization, answer function, templates and metric in [tasks.py](src/synthesis/tasks.py). Include independent correctness and split tests. Track regressions, template frequencies and unique groups by round. Compare requested and approved counts. For studies of teacher bias and degradation, record lineage depth and keep a separate authorized human evaluation set isolated until the end.

</details>

## Coverage

| Status | Scope |
| --- | --- |
| Tested on CPU | Generation, auditing, shards, training, inference, resumption, paired comparison and two-process Gloo on one machine |
| Tested in a controlled environment | Local HTTP teacher contract and PEFT LoRA training with recovery on a tiny random model |
| Pending hardware or service validation | [RTX 3090](configs/rtx3090.yaml), mixed precision, GPU LoRA, [multi-node NCCL](configs/cluster.yaml) and live vLLM |
| Planned | QLoRA, FSDP, Slurm and a web dashboard |

## pstack

The [pstack](https://github.com/cursor/plugins/tree/main/pstack) plugin lives under [`.cursor/`](.cursor/README.md). In Cursor, run `/setup-pstack`, then `/poteto-mode` for the verified workflow.

## Contributing

Read the [contribution guide](CONTRIBUTING.md) and run the local checks before sending changes.

```bash
ruff check .
ruff format --check .
python -m pytest -q
synthesis demo --config configs/ci.yaml --output runs/quick
```

The original code and bundled synthetic examples use the [Apache-2.0 license](LICENSE). Third-party models, data and dependencies retain their own terms.

<p align="center">
  <a href="docs/assets/logo.svg"><img src="docs/assets/logo.svg" alt="Synthesis vector logo" width="48"></a>
</p>
