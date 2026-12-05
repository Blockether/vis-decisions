"""Check both sets of tool bindings against one set of wire fixtures."""

import inspect
import json
import os
import shutil
import subprocess
import tomllib
from dataclasses import asdict, is_dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_tools
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from test_decision_training import checkpoint

from blockether.vis_decisions import tools

ROOT = Path(__file__).resolve().parents[1]
BABASHKA = ROOT / "babashka"
CONTRACT = json.loads((ROOT / "vis-extension.json").read_text())
CASES = json.loads((BABASHKA / "test/resources/decisions-tools.json").read_text())
registered = test_tools.registered


def test_contract_matches_python_registration(registered):
    extension, _ = registered
    declaration = extension.to_declaration()
    assert CONTRACT["version"] == declaration["version"]
    assert (
        CONTRACT["version"]
        == tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    )
    assert declaration == CONTRACT
    methods = CONTRACT["groups"][0]["methods"]
    assert set(CASES) == {row["id"] for row in methods}
    impl = tools.DecisionTools()
    for row in methods:
        method = getattr(impl, row["id"])
        parameters = inspect.signature(method, eval_str=True).parameters.values()
        assert all(p.annotation is str for p in parameters)
        assert row["parameters"] == [
            {
                "name": p.name,
                "type": "string",
                "required": p.default is inspect.Parameter.empty,
            }
            for p in parameters
        ]
        result_schema = {"$defs": CONTRACT["$defs"], **row["result"]}
        Draft202012Validator.check_schema(result_schema)
        Draft202012Validator(result_schema).validate(CASES[row["id"]]["result"])


def test_contract_conforms_to_vis_schema():
    schema_dir = os.environ.get("VIS_CONTRACT_SCHEMA_DIR")
    if not schema_dir:
        pytest.skip("Set VIS_CONTRACT_SCHEMA_DIR to check the Vis extension schema")
    schemas = [json.loads(p.read_text()) for p in Path(schema_dir).glob("*.json")]
    resources = [(schema["$id"], Resource.from_contents(schema)) for schema in schemas]
    registry = Registry().with_resources(resources)
    contract_id = "https://vis.blockether.com/schema/extension.json"
    Draft202012Validator(registry.contents(contract_id), registry=registry).validate(
        CONTRACT
    )


def _wire(data):
    if isinstance(data, list):
        return [_wire(row) for row in data]
    return asdict(data) if is_dataclass(data) else data


@pytest.mark.parametrize("name", CASES)
def test_python_library_matches_tool_fixtures(name, tmp_path, monkeypatch):
    """Use real DecisionTools, with stubs for downloads and the native trainer."""
    root = checkpoint(tmp_path / "checkpoint")
    report = tmp_path / "validation.json"
    report.write_text(
        json.dumps(
            {
                "decision_accuracy": 0.75,
                "action_accuracy": 1.0 if name == "train" else None,
            }
        )
    )
    result = SimpleNamespace(
        checkpoint_dir=root,
        inference_bundle=tmp_path / "inference",
        validation_report=report,
    )
    calls = []

    class Trainer:
        def __init__(self, bundle):
            assert bundle.path == root

        def __enter__(self):
            return self

        def __exit__(self, *_):
            calls.append("closed")

        def train(self, **kwargs):
            calls.append(kwargs)
            return result

        prepare = train

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tools, "Trainer", Trainer)
    monkeypatch.setattr(
        tools.TrainingBundle, "fetch", lambda *_: SimpleNamespace(path=root)
    )
    monkeypatch.setattr(tools, "package", lambda *_: ("a" * 64, 123))
    monkeypatch.setattr(
        tools,
        "_manifest",
        lambda: [
            {
                "id": "laya-typed-decisions",
                "revision": "pinned",
                "artifacts": {"inference": {"bytes": 10}, "training": {"bytes": 20}},
            }
        ],
    )
    case = CASES[name]
    args = case["arguments"]
    python = _wire(getattr(tools.DecisionTools(), name)(**args))
    assert python == json.loads(
        json.dumps(case["result"]).replace("$ROOT", str(tmp_path))
    )
    if name in {"train", "prepare"}:
        assert calls == [{k: v for k, v in args.items() if k != "checkpoint"}, "closed"]


def test_babashka_checkpoint_matches_python(tmp_path):
    bb = shutil.which("bb")
    if not bb:
        pytest.skip("Install Babashka to compare checkpoint inspection")

    checkpoint(tmp_path / "checkpoint")
    expected = asdict(
        tools.DecisionTools().inspect_checkpoint(str(tmp_path / "checkpoint"))
    )
    process = subprocess.run(
        [
            bb,
            "-cp",
            f"{BABASHKA / 'src'}{os.pathsep}{BABASHKA / 'test/resources'}",
            "-e",
            """(require '[vis-decisions.core :as decisions] '[cheshire.core :as json])
            (binding [vis.extension/*host-call* (constantly (System/getProperty "user.dir"))]
              (println (json/generate-string (decisions/inspect-checkpoint "checkpoint"))))""",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(process.stdout) == expected


def test_worker_does_not_download_models(registered, monkeypatch):
    _, module = registered

    def no_network(*args):
        pytest.fail("The worker must not attempt a download")

    monkeypatch.setattr(tools, "_manifest", no_network)
    monkeypatch.setattr(tools.TrainingBundle, "fetch", no_network)
    with pytest.raises(RuntimeError, match="no network access"):
        module.OfflineDecisionTools().models()
    with pytest.raises(RuntimeError, match="no network access"):
        module.OfflineDecisionTools().fetch("laya-typed-decisions@pinned", "weights")
