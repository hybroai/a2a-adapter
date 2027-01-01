import os
from pathlib import Path


def get_hermes_home() -> Path:
    return Path(os.environ["HERMES_HOME"])


def get_hermes_dir(new_subpath: str, old_name: str) -> Path:
    old = get_hermes_home() / old_name
    return old if old.is_dir() and any(old.iterdir()) else get_hermes_home() / new_subpath
