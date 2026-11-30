"""Vis bindings for the ordinary decision-model training library."""

from dataclasses import asdict

from blockether.vis.types import ToolTag

from blockether import vis
from blockether.vis_decisions.tools import (
    ArchiveInfo,
    CheckpointInfo,
    DecisionTools,
    ModelInfo,
    TrainingOutcome,
)


def _presentation(label):
    """Preserve model identities, validation metrics, digests, paths and errors."""

    def render(
        *,
        phase,
        result: list[ModelInfo]
        | CheckpointInfo
        | TrainingOutcome
        | ArchiveInfo
        | None = None,
        error=None,
        **_,
    ):
        if phase == "start":
            return vis.activity.ActivityPresentation(label, "Running")
        if phase == "failure":
            return vis.activity.ActivityPresentation(
                label, "Failed", (vis.activity.ActivityText(str(error)),)
            )
        if phase == "cancelled":
            return vis.activity.ActivityPresentation(label, "Cancelled")
        if phase != "success":
            return None
        assert result is not None
        if isinstance(result, list):
            text = "\n".join(
                f"{row.model_id}: training {row.training_bytes:,} bytes, inference {row.inference_bytes:,} bytes"
                for row in result
            )
            return vis.activity.ActivityPresentation(
                label,
                f"{len(result)} models",
                (vis.activity.ActivityText(text or "No models"),),
            )
        fields = asdict(result)
        text = "\n".join(
            f"{key.replace('_', ' ').capitalize()}: {value}"
            for key, value in fields.items()
        )
        return vis.activity.ActivityPresentation(
            label, "Completed", (vis.activity.ActivityText(text),)
        )

    return render


ext = vis.Extension(
    name="vis-decisions",
    version="0.7.0",
    description="Train, resume, validate and export Laya, GLiNER, Decision 2.0 and D3 models.",
    alias="decisions",
    prompt=(
        "decisions trains Laya, GLiNER, Decision 2.0 and D3 with one runtime. fetch downloads only a verified checkpoint. "
        "train accepts local labeled rows and disjoint held-out rows, and resumes matching partial checkpoints. "
        "prepare exports without training; package includes inference files only. "
        "Training does not activate a gateway alias. Publishing and activation use the Decisions Python client."
    ),
)


_BINDINGS: tuple[tuple[str, str, ToolTag], ...] = (
    ("models", "Read decision model catalog", "observation"),
    ("fetch", "Download training checkpoint", "mutation"),
    ("inspect_checkpoint", "Verify training checkpoint", "observation"),
    ("train", "Train decision model", "mutation"),
    ("prepare", "Export decision model", "mutation"),
    ("package", "Package decision model", "mutation"),
)

for name, label, tag in _BINDINGS:
    ext.method(
        getattr(DecisionTools, name),
        tag=tag,
        activity=vis.activity.Activity(
            label=label,
            show_start=name not in {"models", "inspect_checkpoint"},
            render=_presentation(label),
        ),
    )

ext.expose(DecisionTools(), name="decisions")
