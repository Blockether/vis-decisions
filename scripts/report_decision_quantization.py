"""Compare FP32 and INT8 Vis measurements on labeled decision requests."""

import argparse
import json
from pathlib import Path

from scripts.quantize_decision import _inventory


def _label(answer):
    match answer["type"]:
        case "choice":
            return answer["choice"]
        case "score":
            probabilities = answer["probabilities"]
            return int(
                max(
                    probabilities, key=lambda level: (probabilities[level], -int(level))
                )
            )
        case "noul":
            return answer["noul"] >= 0.5
        case value:
            raise ValueError(f"Unsupported answer type: {value}")


def _score_delta(first, second):
    if isinstance(first, dict) and isinstance(second, dict):
        return max(
            (_score_delta(value, second[key]) for key, value in first.items()),
            default=0.0,
        )
    if type(first) in (float, int) and type(second) in (float, int):
        return abs(first - second)
    return 0.0


def report(rows, fp32, int8, *, held_out):
    if (
        not rows
        or len(rows) != len(fp32["outputs"])
        or len(rows) != len(int8["outputs"])
    ):
        raise ValueError("Measurements must have one result per labeled request")
    count = same = correct_fp32 = correct_int8 = 0
    max_delta = 0.0
    for row, left, right in zip(rows, fp32["outputs"], int8["outputs"], strict=True):
        expected = row["expected"]
        if not expected or set(expected) != set(left) or set(expected) != set(right):
            raise ValueError("Label every question in each measured request")
        for name, gold in expected.items():
            first, second = _label(left[name]), _label(right[name])
            count += 1
            same += first == second
            correct_fp32 += first == gold
            correct_int8 += second == gold
            max_delta = max(max_delta, _score_delta(left[name], right[name]))
    return {
        "held_out": held_out,
        "labeled_questions": count,
        "answer_agreement": same / count,
        "task_accuracy_fp32": correct_fp32 / count,
        "task_accuracy_int8": correct_int8 / count,
        "accuracy_delta_points": 100 * (correct_int8 - correct_fp32) / count,
        "max_rounded_score_delta": max_delta,
        "eligible": held_out
        and 100 * same >= 99 * count
        and 200 * (correct_fp32 - correct_int8) <= count,
        "fp32": {key: fp32[key] for key in ("p50_ms", "p95_ms", "cold_ms")},
        "int8": {key: int8[key] for key in ("p50_ms", "p95_ms", "cold_ms")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True, type=Path)
    parser.add_argument("--fp32", required=True, type=Path)
    parser.add_argument("--int8", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--data", required=True, choices=["held-out", "smoke"])
    args = parser.parse_args()
    result = report(
        [json.loads(line) for line in args.rows.read_text().splitlines()],
        json.loads(args.fp32.read_text()),
        json.loads(args.int8.read_text()),
        held_out=args.data == "held-out",
    )
    print(json.dumps({**result, "archive": _inventory(args.archive)}, indent=2))


if __name__ == "__main__":
    main()
