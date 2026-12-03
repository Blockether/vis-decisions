# Vis Decisions

Train, resume and validate Laya, GLiNER, Decision 2.0 and D3 decision models in Vis. Keep training rows local and prepare verified FP32 bundles for publication.

## Install

Add the extension to `vis.yml` and reload Vis. Use Vis 0.8 or newer. Local training requires Python 3.12 or newer and space for complete checkpoints.

```yaml
extensions:
  vis-decisions:
    source: https://github.com/Blockether/vis-decisions
    version: '0.7.0'
```

## Select the runtime

Use `vis-agent set runtime python` or `vis-agent set runtime babashka` to set the default for new sessions. Vis installs the Decisions implementation for the selected runtime.

For Babashka, use a Vis build with Babashka extension support and a Decisions package that includes `vis-extension.json`. Install `uv` on the Vis gateway's `PATH`. The first tool call uses `uv` to set up Python 3.12 and the pinned Decisions backend in a separate environment. This requires network access and enough space for the dependencies. It does not use the Vis Python runtime.

List model revisions in Babashka with `(decisions/models)`. Tool results have the same fields in both runtimes.

## Use in `py3`

Ask Vis to list model revisions and sizes. Select a complete checkpoint, then give Vis your training file, evaluation file, a new output directory and a quality policy. Use different rows in the two files.

| Tool | Result |
| --- | --- |
| `decisions.models()` | Model revisions and download sizes. |
| `decisions.fetch(model_ref, destination)` | A verified training checkpoint. |
| `decisions.inspect_checkpoint(path)` | The checkpoint identity, revision and saved step. |
| `decisions.train(...)` | A checkpoint, FP32 export and quality report. |
| `decisions.prepare(...)` | A validated FP32 export without training. |
| `decisions.package(inference_bundle, destination)` | An inference archive, SHA-256 digest and size. |

Read revisions and download sizes before you fetch weights:

```python
await decisions.models()
```

Review the quality report before you import a model. Use the [Vis decision-model guide](https://github.com/Blockether/vis/blob/main/resources/vis-docs/decision-models.md) to configure live decisions.

## From your code

In a synchronous Vis extension callback, list the model revisions and training download sizes:

```python
from blockether import vis

for model in vis.tools.decisions.models():
    print(f"{model.model_id}@{model.revision}", model.training_bytes)
```

To use the standalone training library or resume a run, see the [training and inference guide](docs/training-and-inference.md).

## Configuration

| Training key | Use |
| --- | --- |
| `device` | Select `auto`, `cpu`, `mps` or `cuda`. |
| `checkpoint_steps` | Save partial checkpoints at an interval. |
| `lora` | Train low-rank adapters with `rank`, `alpha` and `dropout`. |
| `train_encoder` | Train all Laya encoder weights instead of LoRA. |
| `max_input_tokens` | Limit the input tokens for Decision 2.0 and D3. |

## Development

```bash
uv sync --frozen --python 3.12
uv run ruff format --check . && uv run ruff check .
uv run python -m pytest -q
(cd babashka && bb test)
```

Set `VIS_CONTRACT_SCHEMA_DIR` to `packages/vis-contract/resources/vis-contract/schema` in your Vis checkout to check the contract with pytest. Set `VIS_DECISIONS_UV_INTEGRATION=1` to also test the Babashka tools with the pinned Python backend.
