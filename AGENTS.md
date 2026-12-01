# Vis Decisions guidance
Python library: `src/blockether/vis_decisions/`.

## Invariants
- Vis host imports -> `extension.py` only.
- Laya, GLiNER, Decision 2.0, D3 -> one Transformers 5 pin (`pyproject.toml`, `uv.lock`).
- FP32 parity (`test_laya_export.py`), immutable versions (`test_decision_publication.py`), disjoint validation (`test_gliner_decision_training.py`), private training data.

## Decide
- Catalog and release assets -> use `Blockether/vis`; no copies.
- Binding -> Activity; test running, success, failure and empty (`test_tools.py`).
- Publish -> verify; use human Git identity.

## Commands
- Format/lint -> `ruff`; test -> `pytest`.
