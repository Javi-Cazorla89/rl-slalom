"""Start a single ephemeral macOS job, without a login item or a scheduled repeat."""
import plistlib
import subprocess
import sys
import os
import time
from pathlib import Path


def start(script):
    root = Path(__file__).resolve().parent
    work = root / "work"
    work.mkdir(exist_ok=True)
    label = "local.slalom." + script
    if script in ("follow_queue", "sign_queue"):
        label += "." + str(time.time_ns())
    config = dict(Label=label, WorkingDirectory=str(root), RunAtLoad=True, KeepAlive=False,
                  StandardOutPath=str(work / (script + ".log")), StandardErrorPath=str(work / (script + ".err")),
                  EnvironmentVariables={"RL_HARDWARE": os.environ.get("RL_HARDWARE", "Apple M4, 10 cores, 16 GiB, MacBook Air")},
                  ProgramArguments=["/usr/bin/caffeinate", "-i", sys.executable, "-u", str(root / (script + ".py"))] + (["wait"] if script == "overnight" else []))
    path = work / f"{script}_{time.time_ns()}.plist"
    with path.open("xb") as f:
        plistlib.dump(config, f)
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(path)], check=True)


if __name__ == "__main__":
    if sys.argv[1:] not in (["pilots"], ["overnight"], ["jobs"], ["follow_queue"], ["sign_queue"]):
        sys.exit("Usage: python background.py {pilots,overnight,jobs,follow_queue,sign_queue}")
    start(sys.argv[1])
