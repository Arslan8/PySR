"""Directory-backed component catalog with atomic per-run checkpoints."""

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path

from filelock import FileLock

from .program import LearnedComponent, atomic_write, encode


class RecoverySession:
    def __init__(self, directory, target_id):
        self.path = Path(directory)
        self.target_id = target_id

    @classmethod
    def open_or_create(cls, directory, *, target_id, metadata=None):
        if not isinstance(target_id, str) or not target_id:
            raise ValueError("expected a nonempty target ID")
        session = cls(directory, target_id)
        session.path.mkdir(parents=True, exist_ok=True)
        with session._lock():
            if session._manifest.exists():
                data = session.snapshot()
                if metadata is not None and data["metadata"] != metadata:
                    raise ValueError("incompatible target metadata")
            else:
                session._write(
                    {
                        "schema": 1,
                        "target_id": target_id,
                        "metadata": metadata or {},
                        "catalog": {},
                        "runs": {},
                    }
                )
        return session

    @property
    def _manifest(self):
        return self.path / "session.json"

    def _lock(self):
        return FileLock(str(self.path / ".session.lock"))

    def _write(self, data):
        atomic_write(self._manifest, encode(data) + "\n")

    def snapshot(self):
        data = json.loads(self._manifest.read_text())
        if data["schema"] != 1 or data["target_id"] != self.target_id:
            raise ValueError("session schema or target ID mismatch")
        return data

    def begin_run(self, *, config=None, seed=None):
        run = uuid.uuid4().hex
        with self._lock():
            data = self.snapshot()
            data["runs"][run] = {"config": config or {}, "seed": seed, "tasks": []}
            self._write(data)
        return run

    def _store(self, component):
        # Two fits of the same program may carry different names and statistics.
        artifact = hashlib.sha256(encode(component.manifest).encode()).hexdigest()
        root = self.path / "artifacts"
        root.mkdir(exist_ok=True)
        if not (root / artifact).exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "program"
                component.save(stage)
                os.rename(stage, root / artifact)
        return artifact

    def add(self, component, *, task_id, run_id, data_fingerprint=None):
        with self._lock():
            data = self.snapshot()
            tasks = data["runs"][run_id]["tasks"]
            artifact = self._store(component)
            data["catalog"].setdefault(component.id, artifact)
            tasks.append(
                {
                    "task": task_id,
                    "outcome": "recovered",
                    "program": component.id,
                    "artifact": artifact,
                    "data_fingerprint": data_fingerprint,
                }
            )
            self._write(data)
        return component.id

    def record(self, *, run_id, task_id, outcome, program=None, data_fingerprint=None):
        with self._lock():
            data = self.snapshot()
            if program is not None and program not in data["catalog"]:
                raise ValueError("unknown retained program")
            data["runs"][run_id]["tasks"].append(
                {
                    "task": task_id,
                    "outcome": outcome,
                    "program": program,
                    "data_fingerprint": data_fingerprint,
                }
            )
            self._write(data)

    def select_components(self, ids=None, *, precision=None, arity=None):
        catalog = self.snapshot()["catalog"]
        results = []
        for k in catalog if ids is None else ids:
            c = LearnedComponent.load(self.path / "artifacts" / catalog[k])
            if c.id != k:
                raise ValueError("catalog identity mismatch")
            signature = c.manifest["definitions"][k]
            if (precision is None or precision == signature["precision"]) and (
                arity is None or arity == signature["arity"]
            ):
                results.append(c)
        return results

    def import_from(self, other, ids, *, run_id):
        # Load the whole selection before publishing the destination snapshot.
        components = other.select_components(ids)
        source = other.snapshot()
        origins = {}
        for run, history in source["runs"].items():
            for task in history["tasks"]:
                if task.get("outcome") in ("recovered", "imported"):
                    origins.setdefault(task["program"], []).append(
                        {"run": run, "task": task}
                    )
        with self._lock():
            data = self.snapshot()
            tasks = data["runs"][run_id]["tasks"]
            for c in components:
                artifact = self._store(c)
                data["catalog"].setdefault(c.id, artifact)
                tasks.append(
                    {
                        "outcome": "imported",
                        "source_target": other.target_id,
                        "origins": origins.get(c.id, []),
                        "program": c.id,
                        "artifact": artifact,
                    }
                )
            self._write(data)
