"""Tiny helpers: printing and paths."""

from pathlib import Path

# project root = the folder with main.py. relative paths from the config are
# resolved against this, so it doesn't matter where you launch the script from
ROOT = Path(__file__).resolve().parent.parent


def log(message, level="INFO"):
    # plain ascii on purpose, some windows consoles choke on anything fancy
    print(f"[{level}] {message}", flush=True)


def warn(message):
    log(message, "WARN")


def resolve_path(path):
    p = Path(str(path)).expanduser()
    return p if p.is_absolute() else ROOT / p


def ensure_dir(path):
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
