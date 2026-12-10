import csv
import hashlib
import json
import traceback
from contextlib import redirect_stdout
from datetime import datetime, timezone
from uuid import uuid4

import yaml

from check_env import environment
from .config import ROOT


def now():
    return datetime.now(timezone.utc).isoformat()


def code_hash():
    digest = hashlib.sha256()
    for folder in ("", "optimizers", "experiments", "utils", "models", "objectives"):
        for path in sorted((ROOT / folder).glob("*.py")):
            digest.update(path.relative_to(ROOT).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def history():
    records = [(path.parent, json.loads(path.read_text(encoding="utf-8")))
               for path in (ROOT / "results" / "runs").glob("*/status.json")]
    yield from sorted(records, key=lambda item: item[1]["started"])


class CsvLog:
    def __init__(self, stream):
        self.stream = stream
        self.writer = None

    def __call__(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=tuple(row))
            self.writer.writeheader()
        self.writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                              for key, value in row.items()})
        self.stream.flush()


class Runner:
    def __init__(self, profile, config, device, resume=False):
        self.profile, self.config, self.device, self.resume = profile, config, device, resume
        self.env = environment()
        self.hash = code_hash()
        self.previous = list(history()) if resume else []
        self.records = list(self.previous)
        self.failures = []

    def run(self, experiment, spec, operation):
        descriptor = dict(experiment=experiment, spec=spec, profile=self.profile, config=self.config,
                          device=str(self.device), source_hash=self.hash, environment=self.env)
        key = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
        prior = [(path, status) for path, status in self.previous if status["key"] == key]
        if any(status["status"] == "complete" for _, status in prior):
            print(f"{experiment} {spec} cached", flush=True)
            return True
        started = now()
        run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid4().hex[:10]}"
        path = ROOT / "results" / "runs" / run_id
        path.mkdir(parents=True)
        state = dict(run_id=run_id, key=key, started=started, status="running", **descriptor)
        path.joinpath("config.yaml").write_text(yaml.safe_dump(descriptor, sort_keys=False), encoding="utf-8")
        save_json(path / "status.json", state)
        previous_path = next((p for p, _ in reversed(prior) if (p / "checkpoints" / "latest.pt").exists()), None)
        print(f"{experiment} {spec} [{run_id}]", flush=True)
        try:
            with (path / "stdout.log").open("w", encoding="utf-8") as log:
                with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
                    with redirect_stdout(log):
                        print(f"{experiment} {spec}")
                        try:
                            operation(CsvLog(stream), path, previous_path)
                        except BaseException:
                            traceback.print_exc(file=log)
                            raise
                        print("complete")
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                         error_type=type(error).__name__, error=str(error))
            self.failures.append(run_id)
            print(f"{run_id} {state['status']}: {error}", flush=True)
            if not isinstance(error, Exception):
                raise
        finally:
            state["ended"] = now()
            save_json(path / "status.json", state)
            self.records.append((path, state))
        return state["status"] == "complete"
