"""Record the available analysis environment without importing or training a model.

These snapshots describe the retained environments at capture time. They do not claim that
every historical fit stored its own package versions.

Usage: python revision/environment.py --json revision/environments/laptop.json --requirements requirements.txt
"""

import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess


PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "torch", "captum", "matplotlib",
            "cartopy", "xarray", "zarr", "gcsfs", "dask", "netCDF4", "opencv-python")
PAPER_PACKAGES = PACKAGES[:12]


def cpu_model():
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return platform.processor()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def capture():
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Retained environment at capture time. Historical fits have no per-run version manifest.",
            "python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "cpu_model": cpu_model(),
            "logical_cpus": os.cpu_count(), "packages": packages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--requirements", type=Path)
    args = parser.parse_args()
    record = capture()
    serialized = json.dumps(record, indent=2) + "\n"
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(serialized)
        print(f"-> {args.json}")
    else:
        print(serialized)
    if args.requirements:
        header = ["# Verified retained environment, captured by revision/environment.py.",
                  f"# Python {record['python']} on {record['platform']}.",
                  "# This snapshot is not a per-run lock for historical fits."]
        pins = [f"{name}=={record['packages'][name]}" for name in PAPER_PACKAGES
                if record["packages"][name]]
        args.requirements.parent.mkdir(parents=True, exist_ok=True)
        args.requirements.write_text("\n".join(header + pins) + "\n")
        print(f"-> {args.requirements}")


if __name__ == "__main__":
    main()
