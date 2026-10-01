"""Zero means no application deadline for computation."""
import math
import subprocess


def seconds(value, name="timeout"):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value) or None


def algorithm_timeout(config, kind):
    return seconds(config.get(kind, {}).get("timeout", config.get("timeout", 0)))


def process(command, *, cwd, timeout=None, input=None):
    child = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             encoding="utf-8", errors="replace")
    try:
        stdout, stderr = child.communicate(input=input, timeout=timeout)
        return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)
    except BaseException:
        child.kill()
        child.communicate()
        raise
