#!/usr/bin/env python3
"""Cyclic-symmetry sector extraction for multi-part STEP assemblies. See /app/README.md.

usage: python3 /app/sector.py --step ASSEMBLY.step --config CONFIG.json --out DIR
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sector_lib import pipeline  # noqa: E402
from sector_lib.kernel import StageError  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        config = json.loads(Path(args.config).read_text())
        report = pipeline.run(Path(args.step), config, out)
    except StageError as error:
        report = {"status": "failed", "stage": error.stage, "message": str(error)}
    except Exception as error:  # report rather than crash
        traceback.print_exc()
        report = {"status": "failed", "stage": "internal", "message": f"{type(error).__name__}: {error}"}
    (out / "sector.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
