"""Checkpoint responses immediately, including unsuccessful parse attempts."""
from contextlib import contextmanager
import os
import json
from time import monotonic
from pathlib import Path
from threading import Lock
from ..agents.parsing import DecisionError
from ..io import digest, read_json, write_json


@contextmanager
def run_lock(directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another process is using this run directory") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class RunContext:
    def __init__(self, directory, config, fingerprint, client, resume):
        self.directory, self.config, self.client = Path(directory), config, client
        self.owns_client = False
        self.path = self.directory / "checkpoint.json"
        self.journal = self.directory / "responses.jsonl"
        self.last_save = 0
        self.lock = Lock()
        if self.path.exists():
            if not resume:
                raise ValueError("Run already exists; use --resume or a new output directory")
            self.state = read_json(self.path)
            if self.state.get("fingerprint") != fingerprint:
                raise ValueError("Cannot resume: input, language, templates, database background, Verifier setting, pipeline version or model configuration changed")
        else:
            if resume:
                raise ValueError("No checkpoint to resume")
            if any(p.name != ".lock" for p in self.directory.iterdir()):
                raise ValueError("New run directory must be empty")
            self.state = {"fingerprint": fingerprint, "status": "running", "cache": {}, "requests": [], "stages": {}}
        self.state["status"] = "running"
        self.state.pop("error", None)
        self.replay()
        self.save(force=True)

    def save(self, *, force=False):
        # Every response is durable in the append-only journal. Avoid rewriting
        # all earlier prompts for each of tens of thousands of candidate pairs.
        if not force and monotonic() - self.last_save < 1:
            return
        write_json(self.path, self.state)
        self.last_save = monotonic()

    def record(self, event):
        with self.journal.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.state["journal_records"] = self.state.get("journal_records", 0) + 1

    def replay(self):
        if not self.journal.exists():
            return
        consumed = self.state.get("journal_records", 0)
        count, valid_end = 0, 0
        with self.journal.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # Interrupted append: only the trailing incomplete record is discarded.
                event = json.loads(line)
                valid_end = stream.tell()
                count += 1
                if count <= consumed:
                    continue
                index = event["index"]
                if event["kind"] == "request":
                    entry = event["entry"]
                    self.state["requests"].append({k:v for k,v in entry.items() if k not in {"messages", "response"}})
                else:
                    self.state["requests"][index]["status"] = event["status"]
                    if event["status"] in {"accepted", "profiler_empty_fallback"}:
                        self.state["cache"][event["key"]] = event["response"]
        if count < consumed:
            raise ValueError("Response journal is shorter than the saved checkpoint")
        with self.journal.open("r+b") as stream:
            stream.truncate(valid_end)
        self.state["journal_records"] = count

    def stage(self, name, data):
        with self.lock:
            self.state["stages"][name] = data
            write_json(self.directory / (name + ".json"), data)
            self.save(force=True)

    def ask(self, agent, prompt, parser, *, system=None):
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        key = digest({"agent": agent, "messages": messages})
        cached = self.state["cache"].get(key)
        if cached is not None:
            return parser(cached)
        with self.lock:
            if self.client is None:
                from ..llm import OpenAIClient
                self.client = OpenAIClient(self.config)
                self.owns_client = True
        only_unavailable = True
        for attempt in range(self.config.parse_retries + 1):
            try:
                response = self.client.complete(messages, agent=agent)
            except Exception as exc:
                with self.lock:
                    # Avoid persisting exception text that could contain connection secrets.
                    entry = {"agent": agent, "key": key, "status": "transport_error", "error_type": type(exc).__name__}
                    self.record({"kind": "request", "index": len(self.state["requests"]), "entry": entry})
                    self.state["requests"].append(entry)
                    self.save()
                raise RuntimeError(f"{agent} transport failed ({type(exc).__name__}); checkpoint saved") from None
            entry = {"agent": agent, "key": key, "messages": messages, "response": response.content,
                     "response_id": response.response_id, "finish_reason": response.finish_reason,
                     "usage": response.usage, "status": "received", "attempt": attempt + 1,
                     "response_error": getattr(response, "response_error", None)}
            with self.lock:
                index = len(self.state["requests"])
                self.record({"kind": "request", "index": index, "entry": entry})
                entry = {k:v for k,v in entry.items() if k not in {"messages", "response"}}
                self.state["requests"].append(entry)
                self.save()
            error = entry["response_error"]
            # Do not turn truncated output or invalid decisions into an empty key.
            only_unavailable = only_unavailable and bool(error) and (
                response.finish_reason in {None, "stop"} or error == "refusal")
            try:
                if error:
                    raise DecisionError("Model response unavailable")
                if response.finish_reason not in {None, "stop"}:
                    raise DecisionError("Incomplete or filtered response")
                parsed = parser(response.content)
            except DecisionError:
                with self.lock:
                    entry["status"] = "invalid_decision"
                    self.record({"kind": "decision", "index": index, "status": "invalid_decision"})
                    self.save()
                if attempt == self.config.parse_retries:
                    if agent == "profiler" and only_unavailable:
                        # Both Profiler parsers accept this explicit empty decision.
                        # Keep the fallback distinguishable from a model selection.
                        empty = '{"pk": null}'
                        parsed = parser(empty)
                        with self.lock:
                            entry["status"] = "profiler_empty_fallback"
                            self.record({"kind": "decision", "index": index,
                                         "status": "profiler_empty_fallback", "key": key, "response": empty})
                            self.state["cache"][key] = empty
                            self.save()
                        return parsed
                    raise DecisionError(f"{agent} returned no valid decision after {attempt + 1} attempts") from None
                continue
            with self.lock:
                entry["status"] = "accepted"
                self.record({"kind": "decision", "index": index, "status": "accepted", "key": key, "response": response.content})
                self.state["cache"][key] = response.content
                self.save()
            return parsed

    def usage(self):
        totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        for entry in self.state["requests"]:
            for name in totals:
                totals[name] += entry.get("usage", {}).get(name, 0)
        return {**totals, "requests": len(self.state["requests"]),
                "by_agent": {agent: sum(r["agent"] == agent for r in self.state["requests"])
                             for agent in sorted({r["agent"] for r in self.state["requests"]})}}
