"""Build an INT8 inference archive from a verified FP32 decision bundle."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inventory(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": _digest(path)}


def _zip_files(root: Path, archive: ZipFile) -> None:
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        entry = ZipInfo(path.relative_to(root).as_posix())
        entry.compress_type = ZIP_DEFLATED
        entry.external_attr = 0o100644 << 16
        entry.file_size = path.stat().st_size
        with path.open("rb") as source, archive.open(entry, "w") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)


def quantize_bundle(
    source: Path, output: Path, fp32_sha256: str, *, exclude: tuple[str, ...] = ()
) -> dict:
    import onnxruntime
    from onnxruntime.quantization import QuantType, quantize_dynamic

    if not re.fullmatch(r"[0-9a-f]{64}", fp32_sha256):
        raise ValueError("Invalid source FP32 archive SHA-256")
    if output.exists():
        raise FileExistsError(output)
    if (source / ".vis-verified").read_text().strip() != fp32_sha256:
        raise ValueError("The source does not match the installed FP32 archive")
    provenance = json.loads((source / "PROVENANCE.json").read_text())
    if (provenance["kind"], provenance["format"], provenance["precision"]) != (
        "inference",
        "onnx",
        "fp32",
    ):
        raise ValueError("The source is not an FP32 ONNX inference bundle")
    files = provenance["files"]
    if "model.onnx" not in files:
        raise ValueError("The FP32 inventory has no ONNX graph")
    for name, metadata in files.items():
        relative = PurePosixPath(name)
        path = source / relative
        if (
            relative.is_absolute()
            or any(part in {"", ".", ".."} for part in name.split("/"))
            or not path.resolve().is_relative_to(source.resolve())
            or _inventory(path) != metadata
        ):
            raise ValueError(f"Invalid FP32 inventory entry: {name}")

    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "bundle"
        root.mkdir()
        for name in sorted(
            files.keys() - {"model.onnx", "model.onnx.data"} | {"LICENSE.txt"}
        ):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        graph = source / "model.onnx"
        laya = provenance.get("model") == "laya-typed-decisions"
        if laya:
            # Fold ModernBERT weight transposes so MatMul sees constant weights.
            optimized = Path(temp) / "optimized.onnx"
            options = onnxruntime.SessionOptions()
            options.graph_optimization_level = (
                onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
            )
            options.optimized_model_filepath = str(optimized)
            options.intra_op_num_threads = 1
            onnxruntime.InferenceSession(
                str(graph), sess_options=options, providers=["CPUExecutionProvider"]
            )
            graph = optimized
        operators = ["MatMul", "Gather"]
        quantize_dynamic(
            graph,
            root / "model.onnx",
            op_types_to_quantize=operators,
            per_channel=True,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=list(exclude),
            use_external_data_format=laya or "model.onnx.data" in files,
        )
        provenance.update(
            precision="int8",
            source_fp32_sha256=fp32_sha256,
            quantization={
                "runtime": onnxruntime.__version__,
                "method": "dynamic",
                "operators": operators,
                **({"preprocessing": "ort-basic"} if laya else {}),
                "weight_type": "qint8",
                "per_channel": True,
                "excluded_nodes": list(exclude),
            },
            files={
                path.relative_to(root).as_posix(): _inventory(path)
                for path in sorted(root.rglob("*"))
                if path.is_file() and path.name != "LICENSE.txt"
            },
        )
        data = json.dumps(provenance, indent=2, sort_keys=True) + "\n"
        (root / "PROVENANCE.json").write_text(data)
        staged = Path(temp) / "bundle.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            _zip_files(root, archive)
        output.hardlink_to(staged)
    return {**_inventory(output), "files": provenance["files"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fp32-sha256", required=True)
    parser.add_argument("--exclude-node", action="append", default=[])
    args = parser.parse_args()
    print(
        json.dumps(
            quantize_bundle(
                args.source,
                args.output,
                args.fp32_sha256,
                exclude=tuple(args.exclude_node),
            )
        )
    )


if __name__ == "__main__":
    main()
