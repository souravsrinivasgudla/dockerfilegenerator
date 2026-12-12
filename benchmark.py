#!/usr/bin/env python3
"""benchmark.py: measure how well each local model writes Dockerfiles with dockergen.py.

For every (project x model x run) it copies the project to a temp dir, runs
dockergen.py, and records: did it end up with a Dockerfile that builds AND runs,
how many attempts did that take, and how long did it take.

Quick start:
    python benchmark.py --init                      # create sample projects in ./bench_projects
    python benchmark.py --models llama3.2 qwen2.5-coder:7b
    python benchmark.py --models llama3.2 --only flask_basic fastapi_app --runs 3

Outputs (in ./bench_results): results.md, results.csv, and for every run the generated
Dockerfile plus the full log, so you can read what the model actually wrote.
"""
import argparse
import csv
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

# --------------------------------------------------------------------------- #
# Sample projects (small on purpose: each one tests a different skill)
# --------------------------------------------------------------------------- #
SAMPLES = {
    # Easy baseline: classic Flask app at the project root.
    "flask_basic": {
        "requirements.txt": "flask==3.0.3\n",
        "app.py": (
            "import os\nfrom flask import Flask\n\napp = Flask(__name__)\n\n\n"
            "@app.get('/')\ndef index():\n    return {'status': 'ok'}\n\n\n"
            "if __name__ == '__main__':\n    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))\n"
        ),
    },
    # Package layout: needs `uvicorn app.main:app`, not `main:app`.
    "fastapi_app": {
        "requirements.txt": "fastapi[standard]\n",
        "app/__init__.py": "",
        "app/main.py": (
            "from fastapi import FastAPI\n\napp = FastAPI()\n\n\n"
            "@app.get('/')\ndef root():\n    return {'status': 'ok'}\n"
        ),
    },
    # Non-HTTP-framework CMD: needs `streamlit run ... --server.address=0.0.0.0`.
    "streamlit_app": {
        "requirements.txt": "streamlit\n",
        "app.py": "import streamlit as st\n\nst.title('Hello')\n",
    },
    # The layout that broke the first versions: app lives in a subfolder.
    "nested_backend": {
        "README.md": "# demo\nbackend/ is the Python API, frontend/ is unused here.\n",
        "backend/requirements.txt": "fastapi\nuvicorn\n",
        "backend/main.py": (
            "from fastapi import FastAPI\n\napp = FastAPI()\n\n\n"
            "@app.get('/')\ndef root():\n    return {'status': 'ok'}\n"
        ),
        "frontend/package.json": '{"name": "web", "version": "1.0.0"}\n',
    },
    # No dependency file at all: the model must infer `pip install requests` from imports.
    "no_requirements": {
        "main.py": (
            "import http.server\nimport os\nimport socketserver\n"
            "import requests  # noqa: F401  (deliberately not in any requirements file)\n\n"
            "PORT = int(os.environ.get('PORT', 8080))\n\n"
            "with socketserver.TCPServer(('0.0.0.0', PORT), http.server.SimpleHTTPRequestHandler) as s:\n"
            "    s.serve_forever()\n"
        ),
    },
    # Stretch: not Python. dockergen's hints are Python-focused, so expect this to be hardest.
    "node_express": {
        "package.json": json.dumps({
            "name": "api", "version": "1.0.0",
            "scripts": {"start": "node server.js"},
            "dependencies": {"express": "^4.19.2"},
        }, indent=2) + "\n",
        "server.js": (
            "const express = require('express');\nconst app = express();\n"
            "app.get('/', (_req, res) => res.json({ status: 'ok' }));\n"
            "app.listen(process.env.PORT || 3000, '0.0.0.0');\n"
        ),
    },
    # Hostile to the script's heuristics: the app is 3 levels deep, with a decoy worker service.
    "deep_layout": {
        "README.md": "# monorepo\nservices/api is the HTTP API. services/worker is a batch job, not a web service.\n",
        "services/api/requirements.txt": "fastapi\nuvicorn\n",
        "services/api/src/api/__init__.py": "",
        "services/api/src/api/main.py": (
            "from fastapi import FastAPI\n\napp = FastAPI()\n\n\n"
            "@app.get('/')\ndef root():\n    return {'status': 'ok'}\n"
        ),
        "services/worker/requirements.txt": "requests\n",
        "services/worker/worker.py": "import time\n\nwhile True:\n    time.sleep(60)\n",
    },
    # Hostile to the script: it has no Go support at all.
    "go_service": {
        "go.mod": "module example.com/svc\n\ngo 1.22\n",
        "main.go": (
            "package main\n\nimport (\n\t\"fmt\"\n\t\"net/http\"\n\t\"os\"\n)\n\n"
            "func main() {\n\tport := os.Getenv(\"PORT\")\n\tif port == \"\" {\n\t\tport = \"8080\"\n\t}\n"
            "\thttp.HandleFunc(\"/\", func(w http.ResponseWriter, r *http.Request) {\n"
            "\t\tfmt.Fprint(w, `{\"status\":\"ok\"}`)\n\t})\n"
            "\thttp.ListenAndServe(\"0.0.0.0:\"+port, nil)\n}\n"
        ),
    },
}

PASS = {"success", "success_with_warnings"}   # "it builds AND the container runs"
LABEL = {
    "success": "OK",
    "success_with_warnings": "OK*",          # runs, but some lint warnings remain
    "builds_not_running": "BUILD-ONLY",
    "generated": "GENERATED",
    "failed": "FAIL",
    "timeout": "TIMEOUT",
    "error": "ERROR",
}


def stale_samples(dest: Path) -> list[str]:
    """Sample files that differ from what this version of benchmark.py expects."""
    stale = []
    for name, files in SAMPLES.items():
        for rel, content in files.items():
            p = dest / name / rel
            if p.exists() and p.read_text(encoding="utf-8", errors="replace") != content:
                stale.append(f"{name}/{rel}")
    return stale


def init_samples(dest: Path, force: bool) -> None:
    for name, files in SAMPLES.items():
        d = dest / name
        if d.exists() and not force:
            print(f"  exists, skipping: {d}")
            continue
        for rel, content in files.items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        print(f"  created: {d}")


# --------------------------------------------------------------------------- #
# Environment checks
# --------------------------------------------------------------------------- #
def check_environment(models: list[str]) -> list[str]:
    problems = []
    try:
        p = subprocess.run(["docker", "info"], capture_output=True, timeout=30)
        if p.returncode != 0:
            problems.append("Docker engine is not running. Start Docker Desktop.")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        problems.append("Docker not found or not responding.")
    try:
        ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        with urllib.request.urlopen(f"{ollama_host}/api/tags", timeout=5) as r:
            have = {m["name"] for m in json.load(r).get("models", [])}
        for m in models:
            if m not in have and f"{m}:latest" not in have:
                problems.append(f"Model '{m}' is not pulled. Run: ollama pull {m}")
    except Exception as e:
        problems.append(f"Cannot reach Ollama on localhost:11434 ({e}). Is it running?")
    return problems


def cleanup_docker(tag: str, keep_images: bool) -> None:
    """Best effort: remove leftover smoke containers and the test image."""
    try:
        ids = subprocess.run(["docker", "ps", "-aq", "--filter", "name=dockergen-smoke"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], capture_output=True, timeout=60)
        if not keep_images:
            subprocess.run(["docker", "rmi", "-f", tag], capture_output=True, timeout=60)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# One run
# --------------------------------------------------------------------------- #
def progress_from_log(text: str) -> int:
    """How far a killed run got: Dockerfile versions written (agent) or attempts started (script)."""
    writes = len(re.findall(r"Saved as Dockerfile\.generated \(write", text))
    attempts = [int(n) for n in re.findall(r"=== Attempt (\d+)", text)]
    return writes or (max(attempts) if attempts else 0)


def run_one(args, project: Path, model: str, run_no: int, out_dir: Path) -> dict:
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    tag = f"bench-{project.name.lower().replace('_', '-')}-{slug}:latest"
    run_dir = out_dir / slug / project.name
    run_dir.mkdir(parents=True, exist_ok=True)

    rec = {"project": project.name, "model": model, "run": run_no,
           "status": "error", "attempts": 0, "seconds": 0.0,
           "first_ok": None, "lint_left": None}

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / project.name
        shutil.copytree(project, work, ignore=shutil.ignore_patterns("Dockerfile*", "__pycache__"))
        result_file = Path(tmp) / "result.json"
        env = dict(os.environ, DOCKERGEN_RESULT=str(result_file), PYTHONIOENCODING="utf-8")
        cmd = [sys.executable, str(args.dockergen), str(work), "--model", model,
               "--retries", str(args.retries), "--tag", tag,
               "--smoke-seconds", str(args.smoke_seconds)] + shlex.split(args.gen_args or "")
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", env=env, timeout=args.timeout)
            log = (p.stdout or "") + "\n--- stderr ---\n" + (p.stderr or "")
        except subprocess.TimeoutExpired as e:
            rec["status"] = "timeout"
            partial = e.stdout or ""
            if isinstance(partial, bytes):
                partial = partial.decode("utf-8", "replace")
            log = f"TIMEOUT after {args.timeout}s\n{partial}"
            rec["attempts"] = progress_from_log(partial)
        rec["seconds"] = round(time.time() - t0, 1)

        if result_file.exists():
            try:
                data = json.loads(result_file.read_text(encoding="utf-8"))
                if rec["status"] != "timeout":
                    rec["status"] = data.get("status", "failed")
                rec["attempts"] = data.get("attempts", 0)
                rec["first_ok"] = data.get("first_ok_attempt")
                rec["lint_left"] = data.get("lint_left")
            except ValueError:
                pass
        df = work / "Dockerfile.generated"
        if df.exists():
            shutil.copy(df, run_dir / f"run{run_no}.Dockerfile")
        (run_dir / f"run{run_no}.log").write_text(log, encoding="utf-8")

    cleanup_docker(tag, args.keep_images)
    return rec


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def att_of(r: dict) -> int:
    """Attempts until the container first ran (not when the loop stopped)."""
    return r.get("first_ok") or r["attempts"]


def cell(rs: list[dict]) -> str:
    if len(rs) == 1:
        r = rs[0]
        label = LABEL.get(r["status"], r["status"])
        if r.get("first_ok") and r["first_ok"] != r["attempts"]:
            return f"{label} (ran at att {r['first_ok']} of {r['attempts']}, {r['seconds']:.0f}s)"
        return f"{label} ({r['attempts']} att, {r['seconds']:.0f}s)"
    ok = [r for r in rs if r["status"] in PASS]
    att = f", ran at att {statistics.mean(att_of(r) for r in ok):.1f} avg" if ok else ""
    return f"{len(ok)}/{len(rs)} run{att}"


def fair_section(records: list[dict], models: list[str]) -> list[str]:
    """Compare models only on projects that every model solved in every run."""
    projects = sorted({r["project"] for r in records})
    common = []
    for p in projects:
        good = True
        for m in models:
            rs = [r for r in records if r["project"] == p and r["model"] == m]
            if not rs or any(r["status"] not in PASS for r in rs):
                good = False
        if good:
            common.append(p)
    out = ["", f"## Fair comparison (only projects every model solved in every run: {len(common)})", ""]
    if not common:
        return out + ["No project was solved by every model in every run, so no like-for-like comparison."]
    out += ["Projects: " + ", ".join(common), "",
            "| model | avg attempts until it ran | avg seconds |", "|---|---|---|"]
    for m in models:
        rs = [r for r in records if r["model"] == m and r["project"] in common]
        out.append(f"| {m} | {statistics.mean(att_of(r) for r in rs):.1f} | "
                   f"{statistics.mean(r['seconds'] for r in rs):.0f} |")
    return out


def timeout_note(records: list[dict], models: list[str]) -> list[str]:
    out = []
    for m in models:
        rs = [r for r in records if r["model"] == m]
        t = [r for r in rs if r["status"] == "timeout"]
        if t:
            out.append(f"- {m}: {len(t)} of {len(rs)} runs hit the time limit. Those say 'too slow within the "
                       "limit', not necessarily 'wrong'. Read their logs before drawing conclusions.")
    return (["", "## Timeouts", ""] + out) if out else []


def build_report(records: list[dict], models: list[str]) -> str:
    projects = sorted({r["project"] for r in records})
    lines = ["# Dockerfile generation benchmark", ""]
    lines += ["| project | " + " | ".join(models) + " |",
              "|---|" + "---|" * len(models)]
    for proj in projects:
        row = [proj]
        for m in models:
            rs = [r for r in records if r["project"] == proj and r["model"] == m]
            row.append(cell(rs) if rs else "-")
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Summary per model", "",
              "| model | runs | worked (builds + runs) | avg attempts until it first ran | avg seconds | median seconds |",
              "|---|---|---|---|---|---|"]
    for m in models:
        rs = [r for r in records if r["model"] == m]
        if not rs:
            continue
        ok = [r for r in rs if r["status"] in PASS]
        att = f"{statistics.mean(att_of(r) for r in ok):.1f}" if ok else "-"
        secs = [r["seconds"] for r in rs]
        lines.append(f"| {m} | {len(rs)} | {len(ok)}/{len(rs)} ({100 * len(ok) // len(rs)}%) | "
                     f"{att} | {statistics.mean(secs):.0f} | {statistics.median(secs):.0f} |")

    lines += timeout_note(records, models)
    lines += fair_section(records, models)
    lines += ["", "Legend: OK = built, container started and answered, no lint warnings. "
              "OK* = runs but lint warnings remain. BUILD-ONLY = builds but the container never "
              "passed the smoke test. FAIL = no working Dockerfile within the retry budget. "
              "att = attempt number at which the container FIRST ran (1 = right first time); "
              "'of N' is how many attempts the loop used in total chasing lint warnings. "
              "The summary averages cover only runs that worked, so compare models on the fair table.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark dockergen.py across projects and models.")
    ap.add_argument("--init", action="store_true", help="create the sample projects and exit")
    ap.add_argument("--force", action="store_true", help="with --init: overwrite existing samples")
    ap.add_argument("--projects", type=Path, default=Path("bench_projects"))
    ap.add_argument("--only", nargs="*", help="only these project folder names")
    ap.add_argument("--models", nargs="+", default=["llama3.2"])
    ap.add_argument("--runs", type=int, default=1, help="repeat each combo (models are random)")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--smoke-seconds", type=int, default=30)
    ap.add_argument("--timeout", type=int, default=1200, help="seconds allowed per run")
    ap.add_argument("--dockergen", type=Path, default=None,
                    help="path to the generator script (default: dockergen.py or generate_dockerfile.py next to this file)")
    ap.add_argument("--out", type=Path, default=None,
                    help="results folder (default: bench_results/<generator name>[_<gen-args>])")
    ap.add_argument("--keep-images", action="store_true")
    ap.add_argument("--allow-stale", action="store_true", help="run even if sample projects are out of date")
    ap.add_argument("--gen-args", default="", help='extra flags for the generator. Use the = form: --gen-args=--hints')
    ap.add_argument("--skip-preflight", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    if args.init:
        print(f"Creating sample projects in {args.projects}")
        init_samples(args.projects, args.force)
        return

    if not args.projects.is_dir():
        sys.exit(f"{args.projects} not found. Run: python benchmark.py --init")
    projects = sorted(p for p in args.projects.iterdir() if p.is_dir())
    if args.only:
        projects = [p for p in projects if p.name in args.only]
    if not projects:
        sys.exit("No projects to run.")
    stale = [] if args.allow_stale else stale_samples(args.projects)
    if stale:
        sys.exit("Your sample projects are out of date (they differ from this benchmark.py), so results "
                 "would be unfair. For example the sample apps must read the PORT variable to be able to "
                 "listen on 8080.\nOut of date: " + ", ".join(stale) +
                 "\nFix: python benchmark.py --init --force   (or pass --allow-stale)")
    here = Path(__file__).resolve().parent
    if args.dockergen is None:
        args.dockergen = next((here / n for n in ("dockergen.py", "generate_dockerfile.py")
                               if (here / n).is_file()), None)
    if args.dockergen is None or not args.dockergen.is_file():
        sys.exit("Generator script not found. Put dockergen.py (or generate_dockerfile.py) next to "
                 "benchmark.py, or pass --dockergen PATH.")
    if "DOCKERGEN_RESULT" not in args.dockergen.read_text(encoding="utf-8", errors="replace"):
        sys.exit(f"{args.dockergen.name} is an old version (it cannot report results to the benchmark).\n"
                 "Replace its contents with the latest dockergen.py; its first output line should be "
                 "'dockergen v11'.")
    print(f"Using generator: {args.dockergen}")
    if args.out is None:
        label = args.dockergen.stem
        extra = re.sub(r"[^a-z0-9]+", "", (args.gen_args or "").lower())
        args.out = Path("bench_results") / (label + ("_" + extra if extra else ""))
    print(f"Results will be saved in: {args.out}")

    if not args.skip_preflight:
        problems = check_environment(args.models)
        if problems:
            sys.exit("Fix these first:\n  - " + "\n  - ".join(problems))

    total = len(projects) * len(args.models) * args.runs
    print(f"{len(projects)} projects x {len(args.models)} models x {args.runs} runs = {total} runs.")
    print("Each run can take a few minutes (model generation + docker build). Be patient.\n")

    args.out.mkdir(parents=True, exist_ok=True)
    records, n = [], 0
    for project in projects:
        for model in args.models:
            for run_no in range(1, args.runs + 1):
                n += 1
                print(f"[{n}/{total}] {project.name} | {model} | run {run_no} ...", flush=True)
                rec = run_one(args, project, model, run_no, args.out)
                records.append(rec)
                print(f"      -> {LABEL.get(rec['status'], rec['status'])}, "
                      f"{rec['attempts']} attempt(s), {rec['seconds']:.0f}s", flush=True)

    report = build_report(records, args.models)
    (args.out / "results.md").write_text(report, encoding="utf-8")
    with open(args.out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["project", "model", "run", "status", "attempts", "first_ok", "lint_left", "seconds"])
        w.writeheader()
        w.writerows(records)
    print("\n" + report)
    print(f"Saved: {args.out / 'results.md'}, {args.out / 'results.csv'}, "
          f"and each run's Dockerfile + log under {args.out}/<model>/<project>/")


if __name__ == "__main__":
    main()
