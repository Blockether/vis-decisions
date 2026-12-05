"""Vis bindings for the ordinary decision-model training library."""

from dataclasses import asdict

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


class OfflineDecisionTools(DecisionTools):
    """Use local files only inside the worker."""

    def models(self) -> list[ModelInfo]:
        raise RuntimeError(
            "Use the standalone Decisions library to list models. "
            "The extension worker has no network access."
        )

    def fetch(self, model_ref: str, destination: str) -> CheckpointInfo:
        raise RuntimeError(
            "Use the standalone Decisions library to download a checkpoint. "
            "The extension worker has no network access."
        )


ext = vis.Extension()


def _activity(method):
    """Use the declared label for the detailed Activity output."""

    def render(**event):
        rows = ext.to_declaration()["groups"][0]["methods"]
        label = next(row["activity"]["label"] for row in rows if row["id"] == method)
        return _presentation(label)(**event)

    return vis.activity.Activity(render=render)


for method in (
    OfflineDecisionTools.models,
    OfflineDecisionTools.fetch,
    DecisionTools.inspect_checkpoint,
    DecisionTools.train,
    DecisionTools.prepare,
    DecisionTools.package,
):
    ext.method(method, activity=_activity(method.__name__))

ext.expose(OfflineDecisionTools(), name="decisions")
