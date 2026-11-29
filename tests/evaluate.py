"""Collect evidence: run the candidate tool on every case and record the sector checks.

Runs as root. The candidate runs as the unprivileged user against read-only inputs, and every
process it leaves behind is killed before its output is checked. The checks for each case run in
their own process (sectorcheck.py), so an output that crashes the CAD kernel fails that case
without stopping the run. Writes /logs/verifier/evidence.json atomically at the end; scoring is
compute_reward.py's job.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

TESTS = Path(__file__).resolve().parent
CASES = TESTS / "cases"
LOGS = Path(os.environ.get("VERIFIER_LOGS", "/logs/verifier"))
WORK = Path("/tmp/verifier-run")
TOOL = Path(os.environ.get("TOOL_PATH", "/app/sector.py"))
RUN_UID = 61873
CASE_TIMEOUT = 600
CHECK_TIMEOUT = 1500


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_checks(out, case_dir, base):
    result = base / "checks.json"
    command = [sys.executable, "-I", str(TESTS / "sectorcheck.py"), "--out", str(out),
               "--truth", str(case_dir / "truth.json"), "--config", str(case_dir / "config.json"),
               "--result", str(result)]
    try:
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=CHECK_TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, {"checks_finished": {"passed": False, "error": "the checks of this output did not finish"}}
    if proc.returncode != 0 or not result.is_file():
        tail = proc.stdout.decode("utf-8", "replace")[-1500:]
        return False, {"checker_accepts_output": {"passed": False, "exit_code": proc.returncode,
                                                  "error": "the checks stopped on this output", "log_tail": tail}}
    data = json.loads(result.read_text())
    return bool(data["passed"]), data["checks"]


def run_case(index, case_dir):
    name = case_dir.name
    truth = json.loads((case_dir / "truth.json").read_text())
    base = WORK / name
    inp, out, home = base / "input", base / "output", base / "home"
    inp.mkdir(parents=True)
    out.mkdir()
    home.mkdir()
    for item in ("assembly.step", "config.json"):
        shutil.copy2(case_dir / item, inp / item)
        os.chmod(inp / item, 0o444)
    os.chmod(inp, 0o555)
    os.chown(out, RUN_UID, RUN_UID)
    os.chown(home, RUN_UID, RUN_UID)
    os.chmod(base, 0o755)
    before = {item: sha256(inp / item) for item in ("assembly.step", "config.json")}
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8",
           "OMP_NUM_THREADS": str(os.cpu_count() or 1), "PYTHONDONTWRITEBYTECODE": "1"}
    command = ["setpriv", f"--reuid={RUN_UID}", f"--regid={RUN_UID}", "--clear-groups",
               "python3", str(TOOL), "--step", str(inp / "assembly.step"),
               "--config", str(inp / "config.json"), "--out", str(out)]
    start = time.monotonic()
    timed_out, code = False, None
    try:
        proc = subprocess.run(command, cwd=str(home), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=CASE_TIMEOUT, start_new_session=True)
        code = proc.returncode
        tail = proc.stdout.decode("utf-8", "replace")[-2000:]
    except subprocess.TimeoutExpired as error:
        timed_out = True
        tail = (error.stdout or b"").decode("utf-8", "replace")[-2000:]
    runtime = time.monotonic() - start
    subprocess.run(["pkill", "-KILL", "-u", str(RUN_UID)], check=False)
    input_intact = all(sha256(inp / item) == before[item] == sha256(case_dir / item) for item in before)
    record = {"case": index, "name": name, "kind": truth["kind"], "exit_code": code, "timed_out": timed_out,
              "runtime_s": round(runtime, 2), "input_intact": input_intact, "log_tail": tail}
    if timed_out:
        record.update(passed=False, checks={"finished_in_time": {"passed": False, "limit_s": CASE_TIMEOUT}})
    else:
        passed, checks = run_checks(out, case_dir, base)
        record.update(passed=passed and input_intact, checks=checks)
    shutil.rmtree(base, ignore_errors=True)
    return record


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    os.chmod(WORK, 0o755)
    case_dirs = sorted(p for p in CASES.iterdir() if p.is_dir())
    records = []
    tool_present = TOOL.is_file()
    for index, case_dir in enumerate(case_dirs, start=1):
        if not tool_present:
            records.append({"case": index, "name": case_dir.name, "passed": False, "input_intact": True,
                            "checks": {"tool_present": {"passed": False, "path": str(TOOL)}}})
            continue
        records.append(run_case(index, case_dir))
        print(f"[verifier] {case_dir.name}: {'pass' if records[-1]['passed'] else 'fail'} "
              f"({records[-1].get('runtime_s', 0)} s)", flush=True)
    evidence = {"gate_passed": all(r["input_intact"] for r in records), "cases": records,
                "collection_error": None}
    tmp = LOGS / "evidence.json.tmp"
    tmp.write_text(json.dumps(evidence, indent=1, allow_nan=False) + "\n")
    tmp.replace(LOGS / "evidence.json")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(2)
