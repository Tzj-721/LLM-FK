"""TOML configuration. Relative paths are resolved against the config file."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


@dataclass
class VerifierConfig:
    enabled: bool = True

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("verifier.enabled must be boolean")


@dataclass
class ModelConfig:
    model: str
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    concurrency: int = 4
    timeout: float = 600.0
    max_retries: int = 2
    parse_retries: int = 2
    parameters: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.model or self.concurrency < 1 or self.timeout <= 0:
            raise ValueError("Model, positive concurrency and timeout are required")
        if min(self.max_retries, self.parse_retries) < 0:
            raise ValueError("Retry counts must be nonnegative")
        blocked = {"messages", "model", "stream", "api_key", "base_url", "tools", "tool_choice", "n"}
        if blocked & self.parameters.keys():
            raise ValueError("Reserved model parameters: " + str(blocked & self.parameters.keys()))

    def to_dict(self):
        return asdict(self)


def load_config(config):
    if isinstance(config, dict):
        return deepcopy(config)
    path = Path(config).resolve()
    with path.open("rb") as stream:
        value = tomllib.load(stream)
    for source in value.get("sources", []):
        if "path" in source:
            source["path"] = str((path.parent / source["path"]).resolve())
    discovery = value.get("discovery", {})
    for key in ("inds", "uccs", "cli_jar", "spider_jar", "hyucc_jar", "table_map", "temp_directory"):
        if key in discovery:
            discovery[key] = str((path.parent / discovery[key]).resolve())
    for section in ("ind", "ucc"):
        if "path" in discovery.get(section, {}):
            discovery[section]["path"] = str((path.parent / discovery[section]["path"]).resolve())
    if "jdbc_jars" in discovery:
        discovery["jdbc_jars"] = [str((path.parent / p).resolve()) for p in discovery["jdbc_jars"]]
    return value
