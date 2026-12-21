"""Translate a real cache directory to the path expected by py-tgb."""
import os
from pathlib import Path


def tgb_root(directory):
    from tgb.linkproppred.dataset import PROJ_DIR

    # py-tgb concatenates PROJ_DIR + root even for absolute root strings.
    # Resolve the job's datasets symlink before computing the relative path.
    return os.path.relpath(Path(directory).resolve(), Path(PROJ_DIR).resolve())
