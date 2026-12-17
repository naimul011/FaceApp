"""JSON-lines protocol shared by the GPU workers.

One request per stdin line, any number of events per request on stdout. Real
stdout is kept for the protocol only; anything a library prints goes to stderr.
"""
import json
import os
import sys
import traceback


def serve(handlers, ready=None):
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(**event):
        out.write(json.dumps(event) + "\n")
        out.flush()

    emit(event="ready", **(ready or {}))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        try:
            result = handlers[request["op"]](request, emit)
            emit(event="result", result=result)
        except Exception as exc:  # noqa: BLE001 - reported to the parent
            traceback.print_exc()
            emit(event="error", error=f"{type(exc).__name__}: {exc}")
