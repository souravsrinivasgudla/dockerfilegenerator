#!/usr/bin/env python3
"""agent.py: a tool-calling Dockerfile agent (local LLM through Ollama).

Unlike dockergen.py, nothing is pre-scanned into the prompt. The model gets TOOLS and decides
what to look at:

    list_dir, read_file, grep          explore the project (sandboxed, secrets are unreadable)
    write_dockerfile                   save a Dockerfile; it is linted immediately
    build_image, run_container         docker build, then start it and run its HEALTHCHECK
    finish                             only accepted after run_container has really passed

It reuses the lint rules, build and smoke test from dockergen.py (or generate_dockerfile.py),
which must sit in the same folder.

    python agent.py ./my-project --model qwen2.5-coder:7b
    python agent.py ./my-project --model llama3.1:8b --mode native --verbose

Result JSON (for benchmark.py): set DOCKERGEN_RESULT=path.json
"""
import argparse
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/chat"
MAX_TOOL_CHARS = 3500
MAX_FILE_BYTES = 200_000
# Static Dockerfile problems that are fixed before spending a docker build.
BLOCKING = ("COPY source", "COPY --from", "RUN downloads", "Missing file", "Layer order", "EXPOSE",
            "No HEALTHCHECK", "The HEALTHCHECK", "The FINAL stage", "The final base image")
SECRET_RE = re.compile(r"(^\.env(\..*)?$|\.pem$|\.key$|\.p12$|\.pfx$|id_rsa|id_ed25519|credentials"
                       r"|\.npmrc$|\.pypirc$)", re.I)
SAFE_ENV_RE = re.compile(r"\.(example|sample|template|dist)$", re.I)


def is_secret(p: Path) -> bool:
    return bool(SECRET_RE.search(p.name)) and not SAFE_ENV_RE.search(p.name)


# --------------------------------------------------------------------------- #
# Load the generator module (lint, build, smoke test live there)
# --------------------------------------------------------------------------- #
def load_generator():
    here = Path(__file__).resolve().parent
    for name in ("dockergen.py", "generate_dockerfile.py"):
        p = here / name
        if not p.is_file():
            continue
        spec = importlib.util.spec_from_file_location("dockergen_mod", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        need = ("static_checks", "smoke_test", "health_probe", "docker_build", "docker_ready", "TARGET_PORT")
        if all(hasattr(mod, n) for n in need):
            return mod
    sys.exit("agent.py needs dockergen.py (v14 or newer) or generate_dockerfile.py (v14 contents) "
             "in the same folder. Download the latest dockergen.py.")


# --------------------------------------------------------------------------- #
# Tool definitions (Ollama / OpenAI function-calling schema)
# --------------------------------------------------------------------------- #
def _tool(name, desc, props, required=()):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": list(required)}}}


TOOLS = [
    _tool("list_dir", "List files and folders in a project directory (relative path, default '.').",
          {"path": {"type": "string", "description": "directory, e.g. '.' or 'backend'"}}),
    _tool("read_file", "Read a text file (relative path). Long files are cut: use start_line to continue.",
          {"path": {"type": "string"}, "start_line": {"type": "integer"}, "max_lines": {"type": "integer"}},
          ["path"]),
    _tool("grep", "Search all source files for a regex (case-insensitive). Use it to find ports, "
                  "environment variables and entry points.",
          {"pattern": {"type": "string"}, "path": {"type": "string", "description": "optional folder"}},
          ["pattern"]),
    _tool("write_dockerfile", "Save the complete Dockerfile. It is linted immediately and the problems are returned.",
          {"content": {"type": "string", "description": "the full Dockerfile text"}}, ["content"]),
    _tool("build_image", "Run docker build on the saved Dockerfile. Returns success or the build error.", {}),
    _tool("run_container", "Start the built image, wait until it answers on the exposed port and run its "
                           "HEALTHCHECK. Returns PASS, or FAIL with the container logs.", {}),
    _tool("finish", "Stop. Only accepted after run_container has passed (or when no more writes are possible).",
          {"summary": {"type": "string"}}),
]
HINTS_TOOL = _tool("get_hints", "Return automatic project analysis: framework, entry file, install and "
                                "start commands.", {})


def system_prompt(gen, port: str, native: bool, tools: list) -> str:
    text = """You are a DevOps agent. Your job: produce a production-grade Dockerfile for the project in the
current directory, and PROVE it works.

You cannot see the project directly. Explore it with tools, then write, build and run the Dockerfile.
Suggested plan:
 1. list_dir('.'). Apps are often kept in a subfolder such as backend/, so look inside folders.
 2. read the dependency file (requirements.txt, package.json, pyproject.toml) and the app's entry point.
    Use grep to find the port and environment variables, e.g. grep 'PORT|environ|getenv|listen'.
 3. write_dockerfile. The tool lints it and tells you what is wrong.
 4. build_image, then run_container. Read any error and fix it with another write_dockerfile.
The run ends automatically when run_container passes with no lint problems.

Facts about the tools:
- Paths are relative to the project root. Never guess file names: list_dir first.
- Docker builds from the PROJECT ROOT, so COPY paths are relative to it
  (a file in backend/ is copied with COPY backend/requirements.txt ...).
- Secrets files such as .env cannot be read. grep the source for variable names instead.
- You have a limited number of steps and Dockerfile writes. Do not repeat the same call.
- Read before you write: the dependency file AND the entry point. You cannot save a Dockerfile before that.
- If run_container fails, read the traceback and the Diagnosis carefully. Never resubmit the same Dockerfile.
- If the repo has several apps (for example backend/ and frontend/), containerize the backend service.

Dockerfile requirements (all mandatory):
- Multi-stage: stage 1 is `FROM <slim image> AS builder` and installs dependencies; the final stage
  copies the result with COPY --from=builder and never installs again.
- Small final image: python:3.12-slim or node:22-slim (alpine allowed). Never :latest, never the
  full python or node images.
- Layer order: copy only the dependency file first, install, THEN copy the rest of the code.
- Non-root: create a user and put USER in the FINAL stage (node images already have the user 'node').
- EXPOSE 8080 and make the app listen on 0.0.0.0:8080 (also ENV PORT=8080). Use the framework's own
  flag, e.g. uvicorn --port 8080.
- HEALTHCHECK without curl (slim images lack it). Use the python or node one-liner from the examples.
- CMD in exec form. If the app is backend/app/main.py and you COPY backend/ into /app, the command is
  uvicorn app.main:app.
"""
    text += getattr(gen, "_PY_MULTI", "") + getattr(gen, "_NODE_MULTI", "")
    if not native:
        text += "\nHOW TO CALL TOOLS (this model has no native tool calling):\n"
        text += "Reply with exactly ONE tool call per message, as a JSON object in a ```json block:\n"
        text += '```json\n{"tool": "read_file", "args": {"path": "backend/requirements.txt"}}\n```\n'
        text += ("Wait for the result before the next call. To save a Dockerfile you may instead reply "
                 "with the Dockerfile in a ```dockerfile block (no JSON needed).\nTools:\n")
        for t in tools:
            f = t["function"]
            text += f"- {f['name']}({', '.join(f['parameters']['properties'])}): {f['description']}\n"
    return text.replace("8080", port)


MANIFEST_NAMES = {"requirements.txt", "pyproject.toml", "Pipfile", "package.json", "go.mod", "pom.xml",
                  "build.gradle", "Gemfile", "composer.json", "Cargo.toml"}
ENTRY_NAMES = {"main.py", "app.py", "server.py", "run.py", "manage.py", "wsgi.py", "asgi.py",
               "server.js", "index.js", "app.js", "main.js", "main.go"}


def diagnose(log: str) -> str:
    """Plain-language fixes for the failures small models keep misreading."""
    tips = []
    if "attempted relative import" in log:
        tips.append("The app uses relative imports (from .x import y), so it must be started as a PACKAGE "
                    "module, never as a script. Do not run `python path/to/main.py`. For FastAPI use "
                    "`uvicorn app.main:app` and set WORKDIR to the folder that CONTAINS the `app/` package.")
    m = re.search(r"No module named '([\w.\-]+)'", log)
    if m:
        tips.append(f"Python cannot import '{m.group(1)}'. Either it is a third-party package missing from "
                    "the install step, or it is the app's own package and WORKDIR/COPY put it in the wrong place.")
    if re.search(r"Could not import module|Error loading ASGI app", log):
        tips.append("uvicorn could not find the app. The module path is relative to WORKDIR: if the file is "
                    "/app/app/main.py the target is app.main:app. Check where COPY put the files.")
    if re.search(r'"/[\w./\-]+": not found|COPY failed|failed to calculate checksum', log):
        tips.append("A COPY source does not exist. The build context is the PROJECT ROOT, so paths include "
                    "the subfolder, e.g. COPY backend/requirements.txt .")
    if re.search(r"unable to find user|unknown user|no matching entries in passwd", log, re.I):
        tips.append("The USER does not exist in the final stage. Create it there with useradd.")
    if re.search(r"Permission denied", log):
        tips.append("Permission denied: files are owned by root. Use COPY --chown=user:user or chown -R.")
    if re.search(r"Address already in use", log):
        tips.append("The port is already in use inside the container: start the server only once.")
    return ("\nDiagnosis:\n" + "\n".join(f"- {t}" for t in tips)) if tips else ""


# --------------------------------------------------------------------------- #
# The workspace: tool implementations + verification state
# --------------------------------------------------------------------------- #
def _arg(a: dict, *keys, default=None):
    for k in keys:
        if a.get(k) not in (None, ""):
            return a[k]
    return default


class Workspace:
    def __init__(self, gen, root: Path, args, max_writes: int):
        self.gen, self.root, self.args, self.max_writes = gen, root, args, max_writes
        self.multi = not args.single_stage
        self.out_file = root / args.out
        self.df = None            # current Dockerfile text
        self.warns = []           # lint problems of the current Dockerfile
        self.built = False
        self.ran = False
        self.writes = 0
        self.first_ok = None
        self.best = None          # (df, warns) that built and ran
        self.built_only = None    # built but never ran
        self.done = False
        self.fatal = None
        self.finished = False
        self.counts = {}
        self.seen = {}
        self.read_paths = set()   # files the model has read
        self.hints_used = False
        self.last_failure = None  # why the current Dockerfile failed
        self.dupes = 0
        self.fail_sigs = {}
        self.build_tried = False   # for the CURRENT Dockerfile
        self.run_tried = False
        self.ignore = set(getattr(gen, "IGNORE_DIRS", {".git", "node_modules", "__pycache__"}))

    # ---- dispatch ----
    def call(self, name: str, a) -> str:
        if not isinstance(a, dict):
            a = {}
        self.counts[name] = self.counts.get(name, 0) + 1
        key = name + json.dumps(a, sort_keys=True, default=str)
        self.seen[key] = self.seen.get(key, 0) + 1
        if self.seen[key] >= 3 and name in ("list_dir", "read_file", "grep"):
            return "You already made this exact call 3 times. Use the earlier result or try something different."
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return f"Error: unknown tool '{name}'."
        try:
            out = fn(a)
        except ValueError as e:
            out = f"Error: {e}"
        except Exception as e:  # never let a tool crash the agent
            out = f"Error: {type(e).__name__}: {e}"
        return out if len(out) <= MAX_TOOL_CHARS else out[:MAX_TOOL_CHARS] + "\n...[output truncated]"

    # ---- sandbox ----
    def _path(self, rel) -> Path:
        p = (self.root / str(rel or ".")).resolve()
        if p != self.root and not p.is_relative_to(self.root):
            raise ValueError("that path is outside the project. Use paths relative to the project root.")
        return p

    def _rel(self, p: Path) -> str:
        return "." if p == self.root else p.relative_to(self.root).as_posix()

    # ---- exploring ----
    def t_list_dir(self, a):
        rel = _arg(a, "path", "dir", "directory", default=".")
        p = self._path(rel)
        if not p.exists():
            return f"Error: '{rel}' does not exist. Call list_dir('.') to see what is there."
        if p.is_file():
            return f"'{rel}' is a file ({p.stat().st_size} bytes). Use read_file."
        items = sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower()))
        lines, hidden = [], 0
        for it in items:
            if it.is_dir():
                if it.name in self.ignore:
                    hidden += 1
                    continue
                try:
                    n = sum(1 for _ in it.iterdir())
                except OSError:
                    n = "?"
                lines.append(f"{it.name}/  ({n} items)")
            else:
                note = "  [secrets file: cannot be read]" if is_secret(it) else ""
                lines.append(f"{it.name}  ({it.stat().st_size} bytes){note}")
            if len(lines) >= 80:
                lines.append("... (more entries not shown)")
                break
        head = f"Contents of '{self._rel(p)}':"
        if hidden:
            head += f" ({hidden} dependency/build folders hidden)"
        return head + "\n" + ("\n".join(lines) if lines else "(empty)")

    def t_read_file(self, a):
        rel = _arg(a, "path", "file", "filename")
        if not rel:
            raise ValueError("read_file needs a 'path'.")
        p = self._path(rel)
        if not p.is_file():
            return f"Error: '{rel}' is not a file. Use list_dir to find the right name."
        if is_secret(p):
            return ("Refused: this looks like a secrets file and is not readable. To find which environment "
                    "variables the code uses, call grep with 'environ|getenv|process.env'.")
        data = p.read_bytes()[:400_000]
        if b"\0" in data[:2000]:
            return f"'{rel}' is a binary file."
        lines = data.decode("utf-8", "replace").splitlines()
        self.read_paths.add(self._rel(p))
        start = max(1, int(_arg(a, "start_line", default=1)))
        count = max(1, int(_arg(a, "max_lines", default=150)))
        chunk = lines[start - 1:start - 1 + count]
        body = "\n".join(chunk)
        if len(body) > 3000:
            body = body[:3000]
            end = start - 1 + body.count("\n") + 1
        else:
            end = start - 1 + len(chunk)
        foot = f"\n[lines {start}-{end} of {len(lines)}" + (f"; continue with start_line={end + 1}]" if end < len(lines) else "]")
        return f"{rel}:\n{body}{foot}"

    def t_grep(self, a):
        pattern = _arg(a, "pattern", "query", "regex")
        if not pattern:
            raise ValueError("grep needs a 'pattern'.")
        try:
            rx = re.compile(str(pattern), re.I)
        except re.error as e:
            return f"Error: bad regex: {e}"
        raw = str(_arg(a, "path", default=".")).strip()
        parts = [raw] if self._path(raw).exists() else ([x for x in re.split(r"[\s,;]+", raw) if x] or ["."])
        files = []
        for part in parts:
            base = self._path(part)
            if not base.exists():
                return (f"Error: path '{part}' does not exist, so nothing was searched. "
                        "Call list_dir('.') to see the real folder names.")
            if base.is_file():
                files.append(base)
                continue
            for d, dirs, names in os.walk(base):
                dirs[:] = [x for x in dirs if x not in self.ignore]
                files += [Path(d) / n for n in names]
        hits = []
        for f in files:
            try:
                if is_secret(f) or f.stat().st_size > MAX_FILE_BYTES:
                    continue
                raw = f.read_bytes()
            except OSError:
                continue
            if b"\0" in raw[:2000]:
                continue
            for n, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{self._rel(f)}:{n}: {line.strip()[:160]}")
                    if len(hits) >= 40:
                        break
            if len(hits) >= 40:
                break
        return (f"{len(hits)} match(es) for '{pattern}':\n" + "\n".join(hits)) if hits else f"No matches for '{pattern}'."

    def t_get_hints(self, a):
        self.hints_used = True
        return self.gen.detect_hints(self.root, self.multi)

    # ---- make it explore before it writes ----
    def scan_candidates(self):
        manifests, entries, readmes = [], [], []
        base_depth = len(self.root.parts)
        for d, dirs, names in os.walk(self.root):
            depth = len(Path(d).parts) - base_depth
            dirs[:] = [x for x in dirs if x not in self.ignore and not x.startswith(".")] if depth < 3 else []
            for n in names:
                rel = (Path(d) / n).relative_to(self.root).as_posix()
                if n in MANIFEST_NAMES:
                    manifests.append(rel)
                elif n in ENTRY_NAMES:
                    entries.append(rel)
                elif n.lower().startswith("readme") and depth <= 1:
                    readmes.append(rel)
        key = lambda r: (r.count("/"), r)
        return sorted(manifests, key=key), sorted(entries, key=key), sorted(readmes, key=key)

    def exploration_gap(self):
        if self.hints_used:
            return None
        manifests, entries, readmes = self.scan_candidates()
        missing = []
        if manifests and not any(m in self.read_paths for m in manifests):
            missing.append("a dependency file (candidates: " + ", ".join(manifests[:4]) + ")")
        if entries and not any(e in self.read_paths for e in entries):
            missing.append("the app entry point (candidates: " + ", ".join(entries[:4]) + ")")
        if not missing:
            return None
        extra = f" Also useful: {', '.join(readmes[:3])}." if readmes else ""
        return ("Refused: read the project before writing the Dockerfile. You have not read yet: "
                + "; ".join(missing) + f". Call read_file on them first.{extra} "
                "If the repo has several apps, containerize the backend service.")

    # ---- producing and verifying the Dockerfile ----
    def t_write_dockerfile(self, a):
        content = _arg(a, "content", "dockerfile", "text")
        if not content:
            raise ValueError("write_dockerfile needs the full Dockerfile as 'content'.")
        if self.writes >= self.max_writes:
            return "Write budget used up: you cannot write another Dockerfile. Call finish."
        df = self.gen.extract_dockerfile(str(content))
        if not df:
            return "Error: that is not a Dockerfile (no FROM instruction). Send the complete file."
        gate = self.exploration_gap()
        if gate:
            return gate
        if self.df and df.strip() == self.df.strip() and (self.last_failure or self.warns):
            self.dupes += 1
            why = self.last_failure or "\n".join(self.warns)
            return ("Refused: this Dockerfile is IDENTICAL to your previous one, which failed. It was not saved "
                    "and did not use up a write. Change what the error points at." + (
                        " You keep resending the same file: read the entry point with read_file, or call finish."
                        if self.dupes >= 3 else "") + "\nWhy it failed:\n" + why[-700:] + diagnose(why))
        self.writes += 1
        self.df, self.built, self.ran = df, False, False
        self.build_tried = self.run_tried = False
        self.last_failure = None
        self.out_file.write_text(df, encoding="utf-8")
        self.warns = self.gen.static_checks(df, self.root, self.multi)
        head = f"Saved as {self.out_file.name} (write {self.writes} of {self.max_writes})."
        if not self.warns:
            return head + " Lint: clean. Next: build_image."
        return head + f"\nLint found {len(self.warns)} problem(s):\n" + "\n".join(f"- {w}" for w in self.warns) + \
            "\nFix these with write_dockerfile before building."

    def t_build_image(self, a):
        if self.args.no_build:
            return "Building is disabled (--no-build). Call finish."
        if not self.df:
            return "Error: nothing to build. Call write_dockerfile first."
        if self.built:
            return "This Dockerfile is already built. Call run_container."
        if self.build_tried:
            return ("This exact Dockerfile already failed to build (see the earlier error). Building it again "
                    "changes nothing: fix it with write_dockerfile first.")
        blocking = [w for w in self.warns if w.startswith(BLOCKING)]
        if blocking and self.writes < self.max_writes:
            return "Refusing to build: these static problems would fail or waste a build. Fix them first:\n" + \
                "\n".join(f"- {w}" for w in blocking)
        self.build_tried = True
        ok, tail = self.gen.docker_build(self.root, self.out_file, self.args.tag)
        if ok:
            self.built = True
            return "Build succeeded. Next: run_container."
        if any(e in tail.lower() for e in self.gen.ENV_ERRORS):
            self.fatal = "The Docker engine is not available (start Docker Desktop). This is not a Dockerfile problem."
            return self.fatal
        self.last_failure = tail
        return "Build FAILED. Docker output (last lines):\n" + "\n".join(tail.splitlines()[-25:]) + diagnose(tail)

    def t_run_container(self, a):
        if self.args.no_build or self.args.no_smoke:
            return "Running containers is disabled. Call finish."
        if not self.built:
            return "Error: build_image must succeed first."
        if self.run_tried and not self.ran:
            return ("This exact Dockerfile already failed when run (see the earlier logs). Running it again "
                    "changes nothing: change the Dockerfile with write_dockerfile first.")
        self.run_tried = True
        ok, detail = self.gen.smoke_test(self.args.tag, self.df, self.args.env_file,
                                         self.args.smoke_seconds, self.args.probe_path)
        if not ok:
            self.built_only = self.df
            self.last_failure = detail
            lines = [l.strip() for l in detail.splitlines() if l.strip()]
            sig = lines[-1][:120] if lines else "?"
            self.fail_sigs[sig] = self.fail_sigs.get(sig, 0) + 1
            again = ""
            if self.fail_sigs[sig] >= 2:
                again = (f"\nYou have now seen this same error {self.fail_sigs[sig]} times, so the cause is not what "
                         "you have been changing. Look at how the app is STARTED (CMD, WORKDIR, module path): "
                         "re-read the entry point with read_file.")
            return ("FAIL: " + detail + diagnose(detail) + again + "\n(If the logs show a missing API key or env "
                    "var, that is a runtime setting, not a Dockerfile bug.) Fix the Dockerfile with write_dockerfile.")
        self.ran = True
        self.last_failure = None
        if self.first_ok is None:
            self.first_ok = self.writes
        if self.best is None or len(self.warns) <= len(self.best[1]):
            self.best = (self.df, self.warns)
        if not self.warns:
            self.done = True
            return "PASS: " + detail + "\nAll checks pass, no lint problems. Finished."
        return ("PASS: " + detail + f"\nBut lint still reports {len(self.warns)} problem(s):\n"
                + "\n".join(f"- {w}" for w in self.warns)
                + "\nFix them with write_dockerfile (then build_image and run_container again).")

    def t_finish(self, a):
        if not self.df:
            return "You cannot finish yet: no Dockerfile has been written."
        if self.args.no_build or self.args.no_smoke:
            self.finished = True
            return "Accepted."
        if not self.ran and self.writes < self.max_writes:
            return ("You cannot finish yet: the current Dockerfile has not passed run_container. "
                    "Call build_image, then run_container.")
        if self.warns and self.ran and self.writes < self.max_writes:
            return "You cannot finish yet: lint problems remain:\n" + "\n".join(f"- {w}" for w in self.warns)
        self.finished = True
        return "Accepted."

    # ---- end of run ----
    def finalize(self):
        """Pick the final status and leave the best Dockerfile on disk."""
        lint_left = None
        if self.best:
            df, warns = self.best
            self.out_file.write_text(df, encoding="utf-8")
            status, lint_left = ("success" if not warns else "success_with_warnings"), len(warns)
        elif self.built_only:
            self.out_file.write_text(self.built_only, encoding="utf-8")
            status = "builds_not_running"
        elif (self.args.no_build or self.args.no_smoke) and self.df:
            status = "generated"
        else:
            status = "failed"
        return status, lint_left


# --------------------------------------------------------------------------- #
# Talking to Ollama and parsing tool calls
# --------------------------------------------------------------------------- #
class ToolsUnsupported(Exception):
    pass


def ollama_chat(model, messages, tools, num_ctx, think):
    payload = {"model": model, "messages": messages, "stream": False,
               "options": {"temperature": 0.2, "num_ctx": num_ctx}}
    if tools:
        payload["tools"] = tools
    if think is not None:
        payload["think"] = think
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        if tools and "support" in body.lower() and "tool" in body.lower():
            raise ToolsUnsupported(body)
        sys.exit(f"Ollama error {e.code}: {body[:300]}")
    except urllib.error.URLError as e:
        sys.exit(f"Cannot reach Ollama at {OLLAMA_URL}: {e}\nIs it running? Try: ollama serve")


_DEC = json.JSONDecoder(strict=False)


def parse_calls(text: str, names: set) -> list:
    """Find tool calls written as JSON in plain text (text protocol, or models like qwen2.5-coder
    that write the call into the message instead of using the structured field)."""
    calls, i = [], 0
    while True:
        i = text.find("{", i)
        if i < 0:
            break
        try:
            obj, end = _DEC.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        i = end
        if not isinstance(obj, dict):
            continue
        name = obj.get("tool") or obj.get("name")
        if name in names:
            a = obj.get("args") or obj.get("arguments") or obj.get("parameters") or {}
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except ValueError:
                    a = {}
            calls.append((name, a if isinstance(a, dict) else {}))
    return calls


def trimmed(messages: list, keep: int = 14) -> list:
    """Keep the context small: old tool output is shortened, the recent turns stay whole."""
    if len(messages) <= keep + 2:
        return messages
    out = list(messages[:2])
    for m in messages[2:-keep]:
        c = m.get("content") or ""
        if m["role"] in ("tool", "user") and len(c) > 300:
            m = {**m, "content": c[:200] + "\n...[older output omitted to save context]"}
        out.append(m)
    return out + messages[-keep:]


# --------------------------------------------------------------------------- #
# The agent loop
# --------------------------------------------------------------------------- #
RES = {"status": "failed", "attempts": 0, "steps": 0, "prompt_tokens": 0, "completion_tokens": 0}


def short(a: dict) -> str:
    parts = [f"{k}={str(v)[:40]!r}" for k, v in a.items() if k != "content"]
    if "content" in a:
        parts.append("content=<%d chars>" % len(str(a["content"])))
    return ", ".join(parts)


def run(args):
    gen = load_generator()
    gen.TARGET_PORT = str(args.port)
    root = args.path.resolve()
    if not root.is_dir():
        sys.exit(f"{root} is not a directory")
    if not (args.no_build or args.no_smoke):
        problem = gen.docker_ready()
        if problem:
            sys.exit(f"\n{problem}\n(Or run with --no-build to only generate the file.)")

    max_writes = args.retries + 1 if args.retries is not None else args.max_writes
    ws = Workspace(gen, root, args, max_writes)
    tools = TOOLS + ([HINTS_TOOL] if args.hints else [])
    names = {t["function"]["name"] for t in tools}
    native = args.mode != "text"
    think = False if (getattr(gen, "THINK_MODELS", None) and gen.THINK_MODELS.search(args.model)) else None
    strip = getattr(gen, "strip_thinking", lambda s: s)

    messages = [
        {"role": "system", "content": system_prompt(gen, str(args.port), native, tools)},
        {"role": "user", "content": "The project is in the current directory ('.'). Explore it with the tools, "
                                    "then write, build and run a Dockerfile that meets every requirement."},
    ]
    print(f"agent v2 (tool-calling) | model {args.model} | mode {'native' if native else 'text'} | "
          f"{args.max_steps} steps, {max_writes} writes max\n")
    nudges = 0

    for step in range(1, args.max_steps + 1):
        RES["steps"] = step
        try:
            data = ollama_chat(args.model, trimmed(messages), tools if native else None, args.num_ctx, think)
        except ToolsUnsupported:
            print("  (model has no native tool calling: switching to the text protocol)")
            native = False
            messages[0]["content"] = system_prompt(gen, str(args.port), False, tools)
            data = ollama_chat(args.model, trimmed(messages), None, args.num_ctx, think)
        RES["prompt_tokens"] += data.get("prompt_eval_count") or 0
        RES["completion_tokens"] += data.get("eval_count") or 0
        msg = data.get("message") or {}
        content = strip(msg.get("content") or "")

        native_calls = msg.get("tool_calls") or []
        calls = [(c.get("function", {}).get("name"), c.get("function", {}).get("arguments") or {})
                 for c in native_calls]
        if not calls:
            calls = parse_calls(content, names)
        if not calls:
            df = gen.extract_dockerfile(content)
            if df:
                calls = [("write_dockerfile", {"content": df})]

        assistant = {"role": "assistant", "content": content}
        if native_calls:
            assistant["tool_calls"] = native_calls
        messages.append(assistant)

        if not calls:
            nudges += 1
            print(f"[{step:2d}] (no tool call) {content[:90]!r}")
            if nudges >= 3:
                print("The model stopped using tools. Ending the run.")
                break
            messages.append({"role": "user", "content":
                             "Please call a tool now (list_dir, read_file, grep, write_dockerfile, build_image, "
                             "run_container or finish). You are not done until run_container passes."})
            continue
        nudges = 0

        results = []
        for name, a in calls[:4]:
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except ValueError:
                    a = {}
            res = ws.call(name, a)
            first = res.strip().splitlines()[0][:100] if res.strip() else ""
            print(f"[{step:2d}] {name}({short(a)}) -> {first}")
            if args.verbose:
                print("     " + res.replace("\n", "\n     "))
                if name == "write_dockerfile" and res.startswith("Saved") and ws.df:
                    print("     --- Dockerfile ---\n     " + ws.df.replace("\n", "\n     "))
            results.append((name, res))
            if ws.done or ws.fatal or ws.finished:
                break

        if native_calls:
            for name, res in results:
                messages.append({"role": "tool", "tool_name": name, "content": res})
        else:
            messages.append({"role": "user", "content":
                             "\n\n".join(f"TOOL RESULT ({n}):\n{r}" for n, r in results)})
        if ws.done or ws.fatal or ws.finished:
            break
    else:
        print(f"\nStep budget ({args.max_steps}) used up.")

    status, lint_left = ws.finalize()
    RES.update(status=status, attempts=ws.writes, first_ok_attempt=ws.first_ok, lint_left=lint_left,
               tool_calls=ws.counts)
    print(f"\nResult: {status.upper()} | {RES['steps']} steps, {ws.writes} Dockerfile write(s), "
          f"tools used: {ws.counts} | tokens in/out: {RES['prompt_tokens']}/{RES['completion_tokens']}")
    if ws.fatal:
        print(ws.fatal)
    if status in ("success", "success_with_warnings", "builds_not_running", "generated"):
        print(f"Dockerfile: {ws.out_file}")
        if status != "success":
            print("It did not fully pass every check. Read it before using it.")
    else:
        print("No working Dockerfile was produced. Try a larger model, or raise --max-steps.")
    return status


def main():
    ap = argparse.ArgumentParser(description="Tool-calling Dockerfile agent (local LLM via Ollama).")
    ap.add_argument("path", type=Path, help="project directory (the agent explores it itself)")
    ap.add_argument("--model", default="qwen2.5-coder:7b")
    ap.add_argument("--mode", choices=["auto", "native", "text"], default="auto",
                    help="auto: native tool calling, falling back to JSON-in-text if unsupported")
    ap.add_argument("--max-steps", type=int, default=30, help="max model turns")
    ap.add_argument("--max-writes", type=int, default=6, help="max Dockerfile versions it may write")
    ap.add_argument("--retries", type=int, default=None, help="compat with dockergen.py: writes = retries + 1")
    ap.add_argument("--num-ctx", type=int, default=12288)
    ap.add_argument("--tag", default="dockergen-agent-test:latest")
    ap.add_argument("--out", default="Dockerfile.generated")
    ap.add_argument("--port", default="8080")
    ap.add_argument("--hints", action="store_true", help="also give the agent a get_hints tool (the old analysis)")
    ap.add_argument("--single-stage", action="store_true")
    ap.add_argument("--no-build", action="store_true", help="only write and lint, never run docker")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--smoke-seconds", type=int, default=20)
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--probe-path", default="/")
    ap.add_argument("--verbose", action="store_true", help="print full tool outputs")
    args = ap.parse_args()
    t0 = time.time()
    try:
        run(args)
    finally:
        path = os.environ.get("DOCKERGEN_RESULT")   # used by benchmark.py
        if path:
            RES["seconds"] = round(time.time() - t0, 1)
            Path(path).write_text(json.dumps(RES), encoding="utf-8")


if __name__ == "__main__":
    main()