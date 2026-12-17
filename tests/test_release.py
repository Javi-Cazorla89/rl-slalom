"""The grouped programs must still match the filenames and bytes recorded by the study."""
from pathlib import Path
import hashlib

from reproduce import ROOT, sources


def test_recorded_inputs():
    manifest = Path("replication/inputs.sha256")
    assert manifest.read_bytes() == (ROOT / manifest).read_bytes()
    for line in manifest.read_text().splitlines():
        checksum, name = line.split("  ", 1)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == checksum, name


def test_script_layout():
    for name, source in sources().items():
        assert Path(name).read_bytes() == source.read_bytes()
    assert Path("hopper.py").read_bytes() != Path("replication/hopper/hopper.py").read_bytes()
    assert not Path("models").exists()
