"""Progress and recoverable completed outputs, never partial success artifacts."""
from contextlib import contextmanager
from pathlib import Path
import sys
from threading import Event, Thread, Lock
from time import monotonic
from ..io import write_json


class Progress:
    def __init__(self, output):
        self.output = Path(output) if output is not None else None
        self.started = monotonic()
        self.lock = Lock()
        self.state = {"status": "running", "stage": "starting", "completed": 0}
        self.stop = Event()

    def update(self, stage, **details):
        with self.lock:
            self.state.update(stage=stage, **details)
            self.save()

    def save(self):
        self.state["elapsed_seconds"] = round(monotonic() - self.started, 2)
        if self.output:
            write_json(self.output / "preprocess-state.json", self.state)

    def artifact(self, name, value):
        if self.output:
            write_json(self.output / "completed" / (name + ".json"), value)

    def heartbeat(self):
        while not self.stop.wait(30):
            with self.lock:
                self.save()
                print(f"preprocess: {self.state['stage']} {self.state.get('table', '')} "
                      f"completed={self.state['completed']} elapsed={self.state['elapsed_seconds']}s", file=sys.stderr)


@contextmanager
def track(output):
    progress = Progress(output)
    if progress.output and (progress.output / "prepared.json").exists():
        raise ValueError("Prepared output already exists; choose a new output directory")
    worker = Thread(target=progress.heartbeat, daemon=True)
    worker.start()
    try:
        yield progress
        progress.update("complete", status="complete")
    except BaseException as exc:
        from .database import DatabaseQueryError
        details = {"database_error": exc.details} if isinstance(exc, DatabaseQueryError) else {}
        progress.update(progress.state["stage"], status="failed", error_type=type(exc).__name__, **details)
        raise
    finally:
        progress.stop.set()
        worker.join()
