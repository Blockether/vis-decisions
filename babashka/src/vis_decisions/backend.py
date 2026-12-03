# /// script
# requires-python = "~=3.12.0"
# dependencies = [
#     "vis-decisions @ https://github.com/Blockether/vis-decisions/releases/download/v0.7.1/vis_decisions-0.7.1-py3-none-any.whl#sha256=e450b05929ea8ebea7685e393f628c7cf1dbbc7e11dbc3db4c27f257250e9a6c",
#     "vis-agent==0.8.0",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = [{index = "pytorch-cpu", marker = "sys_platform == 'linux'"}]
# ///
"""Run one Decisions library tool in a separate Python environment."""

import json
import os
import sys
from dataclasses import asdict


def dispatch(request):
    from blockether.vis_decisions.tools import DecisionTools

    tools = DecisionTools()
    commands = {
        "models": tools.models,
        "fetch": tools.fetch,
        "inspect_checkpoint": tools.inspect_checkpoint,
        "train": tools.train,
        "prepare": tools.prepare,
        "package": tools.package,
    }
    result = commands[request["tool"]](**request["arguments"])
    if isinstance(result, list):
        return [asdict(row) for row in result]
    return asdict(result)


def main():
    # Keep progress from Python and native libraries out of the result stream.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        try:
            request = json.loads(sys.stdin.buffer.read())
            value = json.dumps({"result": dispatch(request)}, allow_nan=False)
        except Exception as error:
            value = json.dumps({"error": str(error) or type(error).__name__})
        reply.write(value + "\n")


if __name__ == "__main__":
    main()
