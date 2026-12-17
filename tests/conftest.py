"""Run the original tests in the same isolated study layout as the paper analysis."""
import os
from pathlib import Path
import sys
import tempfile

from reproduce import prepare


def pytest_sessionstart(session):
    session.study = tempfile.TemporaryDirectory()
    folder = Path(session.study.name)
    prepare(folder)
    sys.path.insert(0, str(folder))
    os.chdir(folder)


def pytest_sessionfinish(session):
    os.chdir(session.config.invocation_params.dir)
    sys.path.remove(session.study.name)
    session.study.cleanup()
