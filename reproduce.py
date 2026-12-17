"""Rebuild the paper from the saved runs. No training or network access."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
RECORDS = ROOT / "replication"


def sources():
    """The original filenames used in the run checksums, grouped by role in this release."""
    files = {}
    for folder in ("simulator", "experiments", "analysis", "exploratory"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix not in (".py", ".json", ".md", ".html", ".command") or path.name == "README.md":
                continue
            name = path.name
            if name in files:
                raise ValueError(f"Duplicate study filename: {name}")
            files[name] = path
    files["reproduce.py"] = files.pop("rebuild.py")
    return files


def prepare(folder):
    """Make a self-contained copy with the filenames the original programs expect."""
    files = sources()
    # Only use logged inputs. A working checkout may also contain unrelated local runs.
    manifest = RECORDS / "inputs.sha256"
    files["replication/inputs.sha256"] = manifest
    for line in manifest.read_text().splitlines():
        _, name = line.split("  ", 1)
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid record path: {name}")
        files.setdefault(name, ROOT / name)
    for path in (RECORDS / "outputs").iterdir():
        if path.suffix in (".tex", ".json", ".csv"):
            files[path.relative_to(ROOT)] = path
    for name, source in files.items():
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, dest)


def rebuild():
    if not __debug__:
        raise RuntimeError("Run without optimisation so that all integrity checks are enabled")
    WORK.mkdir(exist_ok=True)
    # A previous build must never supply a missing result.
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        prepare(folder)
        subprocess.run([sys.executable, "-u", "reproduce.py"], cwd=folder, check=True)
        subprocess.run([sys.executable, "sign_report.py"], cwd=folder, check=True, stdout=subprocess.DEVNULL)
        scores = sorted((ROOT / "tables").glob("sign_*"))
        if len(scores) != 10:
            raise ValueError("Expected ten direction score files")
        for path in scores:
            if path.read_bytes() != (folder / "tables" / path.name).read_bytes():
                raise ValueError(f"Recalculated score differs from {path.name}")
        print("All 10 supporting score files match.")
        out = WORK / "rebuilt"
        shutil.copytree(folder / "work/rebuilt", out, dirs_exist_ok=True)
        shutil.copytree(folder / "tables", out / "tables", dirs_exist_ok=True)
        shutil.copy(RECORDS / "outputs/figures.tex", out)
    print(f"Verified results and figure guide: {out}")


if __name__ == "__main__":
    if not sys.argv[1:]:
        rebuild()
    elif sys.argv[1:] == ["prepare"]:
        folder = WORK / "study"
        folder.mkdir(parents=True, exist_ok=False)
        prepare(folder)
        for path in (ROOT / "tables").glob("sign_*"):
            shutil.copy(path, folder / "tables")
        print(f"Study copy ready in {folder}")
    else:
        sys.exit("Usage: python reproduce.py [prepare]")
