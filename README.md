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

The extension asks for permission to read and write files in the workspace. Review this request before you install with `--trust`.

In Babashka, use `(decisions/inspect-checkpoint "checkpoint")` to verify a local Laya training checkpoint. This does not start Python. The other tools report that they are not available in Babashka.

The Python worker uses wheels prepared at install time. The checked-in lock targets CPython 3.14 on macOS arm64. The host must permit `pypi.org` and `files.pythonhosted.org` for HTTPS during installation. Calls do not have network access. Use the standalone Decisions library to list model revisions and download checkpoints.

## Use in `py3`

Select a complete local checkpoint. Give Vis your training file, evaluation file, a new output directory and a quality policy. Use different rows in the two files.

| Tool | Result |
| --- | --- |
| `decisions.inspect_checkpoint(path)` | The checkpoint identity, revision and saved step. |
| `decisions.train(...)` | A checkpoint, FP32 export and quality report. |
| `decisions.prepare(...)` | A validated FP32 export without training. |
| `decisions.package(inference_bundle, destination)` | An inference archive, SHA-256 digest and size. |

Inspect the saved step before you resume training:

```python
await decisions.inspect_checkpoint("checkpoint")
```

Review the quality report before you import a model. Use the [Vis decision-model guide](https://github.com/Blockether/vis/blob/main/resources/vis-docs/decision-models.md) to configure live decisions.

## From your code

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

Set `VIS_CONTRACT_SCHEMA_DIR` to `packages/vis-contract/resources/vis-contract/schema` in your Vis checkout to check the contract with pytest. If `bb` is on `PATH`, pytest compares checkpoint inspection in both runtimes.
