"""Four-agent orchestration over immutable, offline prepared data."""
import csv
from pathlib import Path
from ..agents import Profiler, Interpreter, Refiner, Verifier
from ..config import ModelConfig, VerifierConfig, load_config
from ..io import digest, write_json
from ..prompts import Prompts
from ..types import PreparedDataset, DetectionResult
from .state import RunContext, run_lock

PIPELINE_VERSION = 4


def export_csv(path, pairs, prompts):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Table_A", "Column_A", "Table_B", "Column_B"])
        for pair in pairs:
            writer.writerow([prompts.export_table_name(pair.source.table), pair.source.column,
                             prompts.export_table_name(pair.target.table), pair.target.column])


def detect(prepared, config, output, *, resume=False, client=None):
    config = load_config(config)
    model = ModelConfig(**config.get("llm", {}))
    verifier = VerifierConfig(**config.get("verifier", {}))
    if not isinstance(prepared, PreparedDataset):
        prepared = PreparedDataset.load(prepared)
    prepared.validate()
    if "scope" in config and config["scope"].get("mode", "same_database") != prepared.scope:
        raise ValueError("Detection scope must match the prepared input")
    prompts = Prompts(prepared, config.get("language", "zh"), config.get("database_background", ""))
    fingerprint = digest({"prepared": prepared.fingerprint, "prompts": prompts.fingerprint,
                          "language": prompts.language, "model": model.to_dict(), "pipeline": PIPELINE_VERSION,
                          "verifier_enabled": verifier.enabled})
    with run_lock(output):
        # Validate checkpoint compatibility before creating a network client.
        context = RunContext(output, model, fingerprint, client, resume)
        try:
            write_json(Path(output) / "manifest.json", {"schema_version": 2, "fingerprint": fingerprint,
                       "prepared_fingerprint": prepared.fingerprint, "prompt_fingerprint": prompts.fingerprint,
                       "language": prompts.language, "model": model.to_dict(), "pipeline_version": PIPELINE_VERSION,
                       "database_background": prompts.database_background, "verifier_enabled": verifier.enabled,
                       "table_names": [{"identity": t.identity.__dict__, "display": prompts.export_table_name(t.identity)} for t in prepared.tables]})
            candidates = Profiler().run(prepared, prompts, context)
            knowledge = Interpreter().run(candidates, prompts, context)
            positives = Refiner().run(candidates, knowledge, prompts, context)
            if verifier.enabled:
                foreign_keys = Verifier().run(positives, knowledge, prompts, context)
            else:
                foreign_keys = sorted(positives)
                context.stage("verifier", {"enabled": False, "status": "skipped",
                              "foreign_keys": [p.to_dict() for p in foreign_keys], "removed": []})
            result = DetectionResult(foreign_keys, candidates, knowledge, context.usage())
            write_json(Path(output) / "result.json", result.to_dict())
            export_csv(Path(output) / "foreign_keys.csv", foreign_keys, prompts)
            export_csv(Path(output) / "candidates.csv", candidates, prompts)
            context.state["status"] = "complete"
            context.save(force=True)
            return result
        except BaseException as exc:
            context.state["status"] = "failed"
            context.state["error"] = {"type": type(exc).__name__}
            context.save(force=True)
            raise
        finally:
            if context.owns_client:
                context.client.close()
