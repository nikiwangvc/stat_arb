"""Install the disabled per-user launchd calendar for the existing IBKR demo runner."""
import plistlib
from pathlib import Path

LABEL = "com.nikiwangvc.stat-arb-demo"
ROOT = Path(__file__).resolve().parents[1]


def main():
    if not Path("/etc/localtime").resolve().as_posix().endswith("/America/New_York"):
        raise SystemExit("Set the Mac's calendar timezone to America/New_York before installing.")
    logs = Path.home() / "Library/Logs/stat_arb"
    logs.mkdir(parents=True, exist_ok=True)
    path = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = plistlib.dumps(dict(
        Label=LABEL, Disabled=True,
        ProgramArguments=[str(ROOT / ".venv/ibkr/bin/python"), "-u", str(ROOT / "scripts/ibkr_demo.py"),
                          "--scheduled", "--submit-demo", "--confirm-account", "DUR408573"],
        StartCalendarInterval=[dict(Weekday=d, Hour=21, Minute=0) for d in range(1, 6)],
        StandardOutPath=str(logs / "demo.out.log"), StandardErrorPath=str(logs / "demo.err.log"),
    ))
    if path.exists():
        if path.read_bytes() != contents:
            raise SystemExit(f"Existing launch agent differs; inspect {path} before replacement.")
    else:
        with path.open("xb") as stream:
            stream.write(contents)
    print(path)


if __name__ == "__main__":
    main()
