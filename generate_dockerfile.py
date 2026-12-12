#!/usr/bin/env python3
"""dockergen: generate a Dockerfile with a local LLM (Ollama) and self-repair it.

Loop:  scan project -> ask model -> static checks -> docker build
       -> if build fails, send error tail back to the model -> repeat.

Usage:
    python dockergen.py ./my-project --model qwen2.5-coder:7b
    python dockergen.py ./my-project --no-build        # generate only
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/chat"

# Files that tell the model what kind of project this is.
KEY_FILES = [
    "requirements.txt", "pyproject.toml", "setup.py", "Pipfile", "poetry.lock",
    "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "go.mod", "Cargo.toml", "pom.xml", "build.gradle", "Gemfile",
    "composer.json", "Makefile", "Procfile", ".python-version", ".nvmrc",
    "main.py", "app.py", "manage.py", "server.js", "index.js", "main.go",
    "app/main.py", "app/app.py",
    "README.md",
]
IGNORE_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist",
               "build", ".idea", ".vscode", "target"}
MAX_FILE_CHARS = 3000   # keep the prompt small for small models
MAX_TREE_ENTRIES = 60
TARGET_PORT = "8080"   # required EXPOSE + listen port (change with --port)

_RULES_COMMON = """You are a senior DevOps engineer who writes production-grade Dockerfiles.

Rules (ALL are required):
- Output ONE Dockerfile inside a single ```dockerfile code block, then at most
  three short lines of explanation. Nothing else.
- Small base image: python:3.12-slim or node:22-slim (alpine is fine too). Never the full
  python:3.12 or node:22 image, and never :latest.
- Layer order: copy ONLY the dependency file first (requirements.txt or package*.json), install,
  and only then COPY the rest of the code, so dependencies are not downloaded again when code changes.
- Run as a non-root user: put USER in the FINAL stage. Do not hardcode secrets.
- EXPOSE 8080, and make the app listen on 0.0.0.0:8080 (also set ENV PORT=8080).
- Add a HEALTHCHECK that works WITHOUT curl (slim images do not have it): use the exact python
  or node one-liner given in the hints.
- Use a CMD in exec form.
- Shell-script projects (.sh entry point): install EVERY external command the script runs
  (the Detected hints give the exact apt/apk line and the right base image). Do not invent CLI
  flags for CMD; ENV only overrides a port if the script reads that environment variable. Replace
  an unconditional port assignment in the copied script instead.
  If the hints say a script has CRLF line endings, add right after its COPY:
  RUN sed -i 's/\r$//' <script.sh>
- Only use files and commands that exist in the project context provided.
- Use the "Detected hints" section of the context for the CMD, port, install and HEALTHCHECK lines.
- Only use gunicorn or uvicorn if it appears in requirements.txt.
- Match the language of the project: Node projects use a node image and npm, and never
  pip, python images or requirements.txt. Python projects never use npm.
"""

_MULTI_RULES = """
Multi-stage build rules (REQUIRED):
- Use exactly two stages. Stage 1 is named `builder` (`FROM ... AS builder`): it installs
  dependencies and does any compiling or bundling. Stage 2 is the runtime image: it starts
  again from a slim base and copies only what it needs with `COPY --from=builder`.
- Build tools, package caches and dev dependencies stay in the builder stage only.
- Every `COPY --from=NAME` must name a stage declared earlier with `FROM ... AS NAME`.
- The final stage never runs pip install or npm install again. It copies the result.
- The final stage sets WORKDIR and ENV, copies the application code, switches to a non-root user,
  and defines EXPOSE, HEALTHCHECK and CMD.
- If a Python package needs a compiler, install build-essential in the builder stage only.
"""

_SINGLE_RULES = """
Extra rules for small models:
- Use a SINGLE stage.
"""

_PY_MULTI = """
Shape of a good answer for a Python project (CMD comes from the hints, not this example):

```dockerfile
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080
WORKDIR /app
COPY --from=builder /install /usr/local
COPY . .
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD ["python", "-c", "import socket; socket.create_connection(('127.0.0.1', 8080), 3)"]
CMD ["python", "main.py"]
```
"""

_NODE_MULTI = """
Shape of a good answer for a Node project (start file comes from the hints):

```dockerfile
FROM node:22-slim AS builder
WORKDIR /app
COPY package*.json ./
RUN npm install --omit=dev
COPY . .

FROM node:22-slim
ENV NODE_ENV=production PORT=8080
WORKDIR /app
COPY --from=builder --chown=node:node /app /app
USER node
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD ["node", "-e", "require('net').connect(8080, '127.0.0.1').on('connect', () => process.exit(0)).on('error', () => process.exit(1))"]
CMD ["node", "server.js"]
```
"""

_PY_SINGLE = """
Shape of a good answer for a Python project (CMD comes from the hints, not this example):

```dockerfile
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD ["python", "-c", "import socket; socket.create_connection(('127.0.0.1', 8080), 3)"]
CMD ["python", "main.py"]
```
"""

_NODE_SINGLE = """
Shape of a good answer for a Node project (start file comes from the hints):

```dockerfile
FROM node:22-slim
ENV NODE_ENV=production PORT=8080
WORKDIR /app
COPY package*.json ./
RUN npm install --omit=dev
COPY --chown=node:node . .
USER node
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD ["node", "-e", "require('net').connect(8080, '127.0.0.1').on('connect', () => process.exit(0)).on('error', () => process.exit(1))"]
CMD ["node", "server.js"]
```
"""

SYSTEM_PROMPT = _RULES_COMMON + _MULTI_RULES + _PY_MULTI + _NODE_MULTI
SYSTEM_PROMPT_SINGLE = _RULES_COMMON + _SINGLE_RULES + _PY_SINGLE + _NODE_SINGLE


# --------------------------------------------------------------------------- #
# 1. Project scanning
# --------------------------------------------------------------------------- #
def build_tree(root: Path) -> str:
    entries = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part in IGNORE_DIRS for part in rel.parts) or len(rel.parts) > 2:
            continue
        entries.append(str(rel) + ("/" if p.is_dir() else ""))
        if len(entries) >= MAX_TREE_ENTRIES:
            entries.append("... (truncated)")
            break
    return "\n".join(entries)


MANIFESTS = ("requirements.txt", "pyproject.toml", "package.json", "go.mod")


def nested_manifests(root: Path) -> list[Path]:
    found = []
    for name in MANIFESTS:
        if (root / name).is_file():
            continue
        found += [p for p in root.glob(f"*/{name}")
                  if p.parent.name not in IGNORE_DIRS]
    return found


PIP_NAMES = {"cv2": "opencv-python-headless", "PIL": "pillow", "yaml": "pyyaml",
             "sklearn": "scikit-learn", "bs4": "beautifulsoup4", "dotenv": "python-dotenv",
             "dateutil": "python-dateutil", "jwt": "pyjwt", "psycopg2": "psycopg2-binary",
             "MySQLdb": "mysqlclient", "serial": "pyserial"}


def third_party_imports(base: Path) -> list[str]:
    """Names to pip install, guessed from import lines (stdlib and local modules removed)."""
    stdlib = getattr(sys, "stdlib_module_names", set())
    local = {p.stem for p in base.glob("*.py")} | {p.name for p in base.iterdir() if p.is_dir()}
    files = list(base.glob("*.py")) + [p for p in base.glob("*/*.py") if p.parent.name not in IGNORE_DIRS]
    found = set()
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in re.finditer(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", text, re.M):
            name = m.group(1)
            if name not in stdlib and name not in local and name != "__future__":
                found.add(name)
    return sorted(PIP_NAMES.get(n, n) for n in found)



SHELL_TOOLS = {
    # command: (debian package, alpine package or None when alpine has no equivalent)
    "nc": ("netcat-openbsd", "netcat-openbsd"),
    "netcat": ("netcat-openbsd", "netcat-openbsd"),
    "bash": ("bash", "bash"),
    "fortune": ("fortune-mod", "fortune"),
    "cowsay": ("cowsay", None),
    "curl": ("curl", "curl"),
    "wget": ("wget", "wget"),
    "jq": ("jq", "jq"),
    "git": ("git", "git"),
    "python3": ("python3", "python3"),
    "socat": ("socat", "socat"),
    "openssl": ("openssl", "openssl"),
}


def find_shell_scripts(root: Path, max_depth: int = 2) -> list[Path]:
    """Shell scripts in the project, shallow ones first (same traversal as the lint rules)."""
    base = len(root.parts)
    found = []
    for d, dirs, files in os.walk(root):
        if len(Path(d).parts) - base >= max_depth:
            dirs[:] = []
        dirs[:] = [x for x in dirs if x not in IGNORE_DIRS and not x.startswith(".")]
        found += [Path(d) / f for f in files if f.lower().endswith((".sh", ".bash"))]
    return sorted(found)


def has_crlf(p: Path) -> bool:
    try:
        return b"\r\n" in p.read_bytes()[:8000]
    except OSError:
        return False


def shell_hints(root: Path, multi_stage: bool = True) -> str | None:
    """Advice for projects whose entry point is a shell script (a wisecow.sh-style service)."""
    scripts = find_shell_scripts(root)
    if not scripts:
        return None
    entry = next((s for s in scripts if s.stem.lower() in
                  ("entrypoint", "start", "run", "server", "app", "main")), scripts[0])
    rel = entry.relative_to(root).as_posix()
    try:
        text = entry.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    used = []
    for cmd in SHELL_TOOLS:
        if cmd == "netcat" and "nc" in used:
            continue
        if re.search(r"(?<![\w./-])" + re.escape(cmd) + r"(?![\w./-])", code):
            used.append(cmd)
    first_line = text.splitlines()[0] if text.splitlines() else ""
    needs_bash = ("bash" in used or "bash" in first_line
                  or "function " in code or "[[" in code)
    if needs_bash and "bash" not in used:
        used.append("bash")
    P = TARGET_PORT
    pm = re.search(r"^\s*([A-Z][A-Z0-9_]*)\s*=\s*(\d{2,5})\s*$", code, re.M)
    port_var, port_default = (pm.group(1), pm.group(2)) if pm else (None, None)
    nc_flag_issue = bool(re.search(r"\bnc\s+[^\n|;&]*-[A-Za-z]*N", code))
    missing_on_alpine = [c for c in used if SHELL_TOOLS[c][1] is None]
    writes_runtime = bool(re.search(r"\b(mkfifo|mktemp)\b", code))
    crlf = has_crlf(entry)
    base = "debian:bookworm-slim" if (missing_on_alpine or nc_flag_issue) else "alpine:3.20"

    lines = [f"Shell-script project: the entry point is a shell script, NOT Python/Node. "
             f"Entry script: '{rel}'."]
    if used:
        lines.append("External commands the script runs: " + ", ".join(used)
                     + " - install ALL of them in the FINAL stage (packages installed in a builder "
                       "stage do NOT carry over to the final stage).")
    for c in missing_on_alpine:
        lines.append(f"- '{c}' is NOT available in Alpine 3.20 main/community repositories "
                     f"('apk add {c}' fails with \"no such package\"). Use debian:bookworm-slim, where it "
                     "is a normal apt package.")
    if nc_flag_issue:
        lines.append("- The script calls 'nc -N' (or similar flags): BusyBox nc on alpine does not "
                     "support -N. Debian's netcat-openbsd does.")
    if port_var:
        lines.append(f"The script unconditionally assigns {port_var}={port_default}; Docker ENV will NOT "
                     f"override this shell assignment. It does NOT parse command-line flags, so do NOT add "
                     f"\"-p {P}\" to CMD. In the builder, replace the assignment after COPY with: "
                     f"RUN sed -i 's/^[[:space:]]*{port_var}[[:space:]]*=[[:space:]]*{port_default}"
                     f"[[:space:]]*$/{port_var}={P}/' {entry.name}")
    else:
        lines.append(f"No port variable was detected: read how the script chooses its port and make it listen "
                     f"on 0.0.0.0:{P}. Use ENV only if the script reads that environment variable; do not "
                     "invent CLI flags.")
    if writes_runtime:
        lines.append("The script creates files in its working directory at runtime (mkfifo/mktemp), so "
                     "/app must be writable by the runtime user: chown -R appuser:appuser /app BEFORE "
                     "the USER instruction.")
    if crlf:
        lines.append(f"IMPORTANT: '{rel}' has Windows CRLF line endings. Inside the container every line "
                     f"then fails with ': not found' and 'bad variable name'. Add this directly after its "
                     f"COPY:\n  RUN sed -i 's/\\r$//' {entry.name}\n"
                     "No other fix will work until the line endings are stripped.")

    deb_pkgs = sorted({SHELL_TOOLS[c][0] for c in used})
    if "fortune" in used:
        deb_pkgs.append("fortunes-min")          # fortune-mod ships no data files on Debian
    if needs_bash and "bash" not in deb_pkgs:
        deb_pkgs.append("bash")
    alp_pkgs = sorted({SHELL_TOOLS[c][1] for c in used if SHELL_TOOLS[c][1]})

    shape = ["",
             "Use exactly this shape (multi-stage: the builder normalizes the script, applies any hardcoded "
             "port change, and syntax-checks; the final stage installs the runtime tools):",
             "",
             f"FROM {base} AS builder",
             "WORKDIR /app",
             f"COPY {rel} .",
             ("RUN " + " && ".join(
                 ([f"sed -i 's/\\r$//' {entry.name}"] if crlf else [])
                 + ([f"sed -i 's/^[[:space:]]*{port_var}[[:space:]]*=[[:space:]]*{port_default}"
                     f"[[:space:]]*$/{port_var}={P}/' {entry.name}"] if port_var else [])
                 + [f"sh -n {entry.name}"])),
             "",
             f"FROM {base}"]
    if base.startswith("debian"):
        shape.append('ENV PATH="/usr/games:$PATH"')
        shape.append("RUN apt-get update && apt-get install --no-install-recommends -y "
                     + " ".join(deb_pkgs) + " && rm -rf /var/lib/apt/lists/*")
    else:
        shape.append("RUN apk add --no-cache " + " ".join(alp_pkgs))
    shape += ["WORKDIR /app",
              f"COPY --from=builder /app/{entry.name} /app/{entry.name}"]
    shape.append("RUN adduser -D appuser && chown -R appuser:appuser /app" if base.startswith("alpine")
                 else "RUN useradd --create-home appuser && chown -R appuser:appuser /app")
    shape += ["USER appuser",
              f"EXPOSE {P}"]
    if base.startswith("debian"):
        shape.append(f'HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 '
                     f'CMD ["bash", "-c", "echo > /dev/tcp/127.0.0.1/{P}"]')
    else:
        shape.append(f"HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 "
                     f"CMD wget -q -O /dev/null http://127.0.0.1:{P}/ || exit 1")
    shape.append(f'CMD ["bash", "{entry.name}"]' if needs_bash else f'CMD ["sh", "{entry.name}"]')
    if base.startswith("debian"):
        shape += ["",
                  "Note: on Debian the fortune/cowsay binaries live in /usr/games, which is why the "
                  "ENV PATH line is required.",
                  "If cowsay is dropped you may use alpine:3.20 with: RUN apk add --no-cache "
                  + (" ".join(alp_pkgs) or "bash")
                  + " and the alpine wget HEALTHCHECK shown above."]
    return "\n".join(lines + shape)


def node_hints(root: Path, multi_stage: bool = True) -> str | None:
    pj = root / "package.json"
    if not pj.is_file():
        return None
    try:
        data = json.loads(pj.read_text(encoding="utf-8", errors="replace"))
    except ValueError:
        data = {}
    scripts = data.get("scripts") or {}
    deps = list((data.get("dependencies") or {}).keys())
    entry = None
    m = re.search(r"node\s+(\S+)", scripts.get("start", ""))
    if m:
        entry = m.group(1)
    entry = entry or data.get("main") or next(
        (n for n in ("server.js", "index.js", "app.js", "main.js") if (root / n).is_file()), "index.js")
    code_port, reads_env = None, False
    for n in (entry, "server.js", "index.js", "app.js"):
        f = root / n
        if f.is_file():
            text = f.read_text(encoding="utf-8", errors="replace")
            reads_env = reads_env or "process.env.PORT" in text
            pm = re.search(r"listen\(\s*(?:process\.env\.PORT\s*\|\|\s*)?(\d+)", text)
            if pm:
                code_port = pm.group(1)
                break
    P = TARGET_PORT
    has_build = "build" in scripts
    inst = "npm ci" if (root / "package-lock.json").is_file() else "npm install"
    lines = [
        "Node.js project (NOT Python): do NOT use pip, requirements.txt or a python image.",
        "Base image: node:22-slim (older Node versions are end-of-life).",
        f"Dependencies in package.json: {', '.join(deps) or 'none'}",
    ]
    if multi_stage:
        if has_build:
            lines.append(f"Builder stage (FROM node:22-slim AS builder): COPY package*.json ./ ; RUN {inst} ; "
                         "COPY . . ; RUN npm run build ; RUN npm prune --omit=dev")
        else:
            lines.append(f"Builder stage (FROM node:22-slim AS builder): COPY package*.json ./ ; "
                         f"RUN {inst} --omit=dev ; COPY . .")
        lines.append(f'Final stage (FROM node:22-slim): ENV NODE_ENV=production PORT={P} ; WORKDIR /app ; '
                     f'COPY --from=builder --chown=node:node /app /app ; USER node ; EXPOSE {P} ; '
                     f'CMD ["node", "{entry}"]')
        lines.append("The final stage must NOT run npm install again.")
    else:
        lines.append(f"Install with: COPY package*.json ./ then RUN {inst} --omit=dev")
        lines.append(f'Start with: CMD ["node", "{entry}"]')
    lines.append(f"Required port: {P}. The app must listen on process.env.PORT (set ENV PORT={P}).")
    if code_port and code_port != P and not reads_env:
        lines.append(f"WARNING: the source hard-codes port {code_port} and ignores process.env.PORT, so "
                     f"the container will not answer on {P}. The code needs: listen(process.env.PORT || {P}).")
    lines.append("HEALTHCHECK (slim images have no curl), use exactly: "
                 f'HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD ["node", "-e", '
                 f'"require(\'net\').connect({P}, \'127.0.0.1\').on(\'connect\', () => process.exit(0))'
                 f'.on(\'error\', () => process.exit(1))"]')
    lines.append("The node image already has a non-root user called 'node': use USER node (no useradd needed).")
    if not has_build:
        lines.append("package.json has NO build script: do NOT run npm run build.")
    return "\n".join(lines)


def detect_hints(root: Path, multi_stage: bool = True) -> str:
    py_nested = [p for p in nested_manifests(root) if p.name in ("requirements.txt", "pyproject.toml")]
    if not py_nested and not any((root / n).is_file() for n in ("requirements.txt", "pyproject.toml", "Pipfile")):
        nh = node_hints(root, multi_stage)
        if nh:
            return "## Detected hints\n" + nh
    looks_python = (bool(py_nested)
                    or any((root / n).is_file() for n in ("requirements.txt", "pyproject.toml", "Pipfile", "setup.py"))
                    or any(root.glob("*.py"))
                    or any(p for p in root.glob("*/*.py") if p.parent.name not in IGNORE_DIRS))
    if not looks_python:
        sh = shell_hints(root, multi_stage)
        if sh:
            return "## Detected hints\n" + sh
        # Never invent Python advice for a project that is not Python: be honest instead.
        return ("## Detected hints\n"
                "The project type was NOT recognised automatically (no Python or Node project files at the top "
                "level or one folder down). Do not assume Python or Node. Work out the language and layout from "
                "the directory tree below: the app may live in a deeper folder, and files such as go.mod, "
                "Cargo.toml or pom.xml identify other languages.\n"
                f"All the general rules still apply: multi-stage build, small final image, non-root user, "
                f"EXPOSE {TARGET_PORT} with the app listening on 0.0.0.0:{TARGET_PORT} (read the PORT variable), "
                "a HEALTHCHECK without curl, and a CMD in exec form.")
    base = py_nested[0].parent if py_nested else root
    prefix = base.relative_to(root).as_posix() + "/" if base != root else ""
    deps = ""
    for n in ("requirements.txt", "pyproject.toml", "Pipfile"):
        f = base / n
        if f.is_file():
            deps += f.read_text(encoding="utf-8", errors="replace").lower()
    entry = next((n for n in ("app.py", "main.py", "server.py", "run.py", "manage.py",
                              "app/main.py", "app/app.py", "src/main.py")
                  if (base / n).is_file()), None)
    mod = entry[:-3].replace("/", ".") if entry else "main"
    hints = []
    pip_builder = "RUN pip install --no-cache-dir --prefix=/install"
    if prefix:
        if multi_stage:
            hints.append(
                f"IMPORTANT: the Python app lives in the subfolder '{prefix}', NOT the project root.\n"
                f"Use exactly these lines:\n"
                f"  builder stage: COPY {prefix}requirements.txt ./\n"
                f"  builder stage: {pip_builder} -r requirements.txt\n"
                f"  final stage:   COPY --from=builder /install /usr/local\n"
                f"  final stage:   COPY {prefix} ./\n"
                f"The CMD runs relative to /app, so use the file name without '{prefix}'.")
        else:
            hints.append(
                f"IMPORTANT: the Python app lives in the subfolder '{prefix}', NOT the project root.\n"
                f"Use exactly these lines:\n"
                f"  COPY {prefix}requirements.txt ./\n"
                f"  RUN pip install --no-cache-dir -r requirements.txt\n"
                f"  COPY {prefix} ./\n"
                f"The CMD runs relative to /app, so use the file name without '{prefix}'.")
    elif not (root / "requirements.txt").is_file():
        pkgs = third_party_imports(base)
        if multi_stage:
            install = (f"Third-party packages imported by the code: {', '.join(pkgs)}.\n"
                       f"  builder stage: {pip_builder} {' '.join(pkgs)}") if pkgs else \
                      "The code only uses the standard library: nothing to install in the builder stage."
            tail = ("\n  final stage:   COPY --from=builder /install /usr/local\n"
                    "  final stage:   COPY . .") if pkgs else "\n  final stage:   COPY . ."
        else:
            install = (f"Third-party packages imported by the code: {', '.join(pkgs)}. Install them with exactly:\n"
                       f"  RUN pip install --no-cache-dir {' '.join(pkgs)}") if pkgs else \
                      "The code only uses the standard library: no pip install is needed."
            tail = "\nA plain COPY . . followed by the pip install line is fine."
        hints.append("There is NO requirements.txt in this project. Do NOT write COPY requirements.txt, "
                     "do NOT write pip install -r requirements.txt, and never download one with wget or curl.\n"
                     + install + tail)
    elif multi_stage:
        hints.append("Install dependencies in the builder stage with:\n"
                     f"  {pip_builder} -r requirements.txt\n"
                     "  then in the final stage: COPY --from=builder /install /usr/local")
    P = TARGET_PORT
    note = ""
    if "streamlit" in deps:
        kind = "Streamlit app"
        cmd = f'CMD ["streamlit","run","{entry or "app.py"}","--server.port={P}","--server.address=0.0.0.0"]'
    elif "fastapi" in deps:
        kind = "FastAPI app (uvicorn is bundled with fastapi[standard])"
        cmd = f'CMD ["uvicorn","{mod}:app","--host","0.0.0.0","--port","{P}"]'
    elif "django" in deps:
        kind = "Django app"
        cmd = f'CMD ["python","manage.py","runserver","0.0.0.0:{P}"]'
    elif "flask" in deps:
        kind = "Flask app"
        cmd = f'CMD ["python","-m","flask","--app","{mod}","run","--host","0.0.0.0","--port","{P}"]'
        note = " (the Flask object must be called 'app'; use gunicorn only if it is in requirements)"
    else:
        kind = "Plain Python"
        cmd = f'CMD ["python","{entry or "main.py"}"]'
        note = f" (the script must listen on 0.0.0.0 and read the PORT env var, default {P})"
    hints.append(f"{kind}. Required port: {P}. Use: {cmd}{note}")
    hints.append(f"Final stage ENV: ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT={P}")
    hints.append("HEALTHCHECK (slim images have no curl), use exactly: "
                 f'HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD ["python", "-c", '
                 f'"import socket; socket.create_connection((\'127.0.0.1\', {P}), 3)"]')
    hints.append(f"Entry file guess: {prefix}{entry or 'unknown'}")
    return "## Detected hints\n" + "\n".join(hints)


def scan_project(root: Path, multi_stage: bool = True) -> str:
    parts = [detect_hints(root, multi_stage), f"## Directory tree (depth 2)\n{build_tree(root)}"]
    for name in KEY_FILES:
        f = root / name
        if f.is_file():
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if len(text) > MAX_FILE_CHARS:
                text = text[:MAX_FILE_CHARS] + "\n... (truncated)"
            parts.append(f"## {name}\n{text}")
    for p in nested_manifests(root):
        try:
            parts.append(f"## {p.relative_to(root).as_posix()}\n{p.read_text(encoding='utf-8', errors='replace')[:MAX_FILE_CHARS]}")
        except OSError:
            pass
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# 2. Talking to Ollama
# --------------------------------------------------------------------------- #
THINK_MODELS = re.compile(r"qwen3|deepseek-r1", re.I)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning that some models (qwen3, deepseek-r1) put in the reply."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return re.sub(r"<think>.*", "", text, flags=re.S).strip()


def chat(model: str, messages: list, num_ctx: int = 8192, think: bool | None = None) -> str:
    body = {"model": model, "messages": messages, "stream": False,
            "options": {"temperature": 0.2, "num_ctx": num_ctx}}
    if think is not None:
        body["think"] = think
    for _ in range(2):
        req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                return strip_thinking(json.load(resp)["message"]["content"])
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if "think" in body and "think" in detail.lower():
                body.pop("think")      # this model or Ollama version has no think option: retry without
                continue
            sys.exit(f"Ollama returned HTTP {e.code}: {detail[:300]}")
        except urllib.error.URLError as e:
            sys.exit(f"Cannot reach Ollama at {OLLAMA_URL}: {e}\n"
                     f"Is it running? Try: ollama serve  /  ollama pull {model}")
    sys.exit("Ollama request failed twice.")


def extract_dockerfile(reply: str) -> str | None:
    m = re.search(r"```(?:dockerfile|Dockerfile)?\s*\n(.*?)```", reply, re.S)
    text = m.group(1).strip() if m else reply.strip()
    return text + "\n" if re.search(r"^\s*FROM\s+", text, re.M) else None


# --------------------------------------------------------------------------- #
# 3. Never trust model output blindly: static checks
# --------------------------------------------------------------------------- #
def has_file_named(root: Path, name: str, max_depth: int = 4) -> bool:
    """True if a file called `name` exists in the project (dependency and hidden folders skipped)."""
    base = len(root.parts)
    for d, dirs, files in os.walk(root):
        if len(Path(d).parts) - base >= max_depth:
            dirs[:] = []
        dirs[:] = [x for x in dirs if x not in IGNORE_DIRS and not x.startswith(".")]
        if name in files:
            return True
    return False


def static_checks(df: str, root: Path | None = None, multi_stage: bool = True) -> list[str]:
    warns = []
    lines = [l.strip() for l in df.splitlines() if l.strip() and not l.startswith("#")]
    froms = [l for l in lines if l.upper().startswith("FROM ")]
    if not froms:
        warns.append("No FROM instruction.")
    for f in froms:
        img = f.split()[1]
        if img != "scratch" and (":" not in img or img.endswith(":latest")):
            warns.append(f"Unpinned base image: {img}")
    for m in re.finditer(r"^\s*USER\s+([^\s:]+)", df, re.M | re.I):
        name = m.group(1)
        known = {"root", "nobody", "node", "www-data", "postgres", "nginx"}
        if name.lower() not in known and not name.isdigit() and not name.startswith("$"):
            if not re.search(rf"\b(useradd|adduser)\b[^\n]*\b{re.escape(name)}\b", df):
                warns.append(f"USER {name} is never created (no useradd/adduser). The build "
                             f"passes but the container will fail to start. Add it in the stage that has the USER: "
                             f"Debian/slim images: RUN useradd --create-home {name} && chown -R {name} /app ; "
                             f"Alpine images (no useradd): RUN adduser -D {name}")
    if not any(l.upper().startswith("USER ") for l in lines):
        warns.append("No USER instruction: container runs as root.")
    if not any(l.upper().startswith(("CMD", "ENTRYPOINT")) for l in lines):
        warns.append("No CMD or ENTRYPOINT.")
    if any(l.upper().startswith("ADD ") and "http" not in l for l in lines):
        warns.append("ADD used where COPY is enough.")
    if re.search(r"(curl|wget)[^|\n]*\|\s*(sh|bash)", df):
        warns.append("Pipes a download into a shell (curl | sh).")
    if re.search(r"^\s*ENV\s+\w*(PASSWORD|SECRET|TOKEN|API_KEY)\w*\s*=?\s*\S+", df, re.I | re.M):
        warns.append("Possible secret hardcoded in ENV.")
    if "apt-get install" in df and "--no-install-recommends" not in df:
        warns.append("apt-get install without --no-install-recommends.")
    has_req = bool(root and has_file_named(root, "requirements.txt"))
    if root and not has_req and re.search(r"pip\s+install[^\n]*-r\s+requirements\.txt", df):
        warns.append("Missing file: pip install -r requirements.txt, but this project has no "
                     "requirements.txt. Install packages by name instead (see Detected hints).")
    if root and (root / "package.json").is_file():
        try:
            scripts = json.loads((root / "package.json").read_text(encoding="utf-8", errors="replace")).get("scripts") or {}
        except ValueError:
            scripts = {}
        if re.search(r"npm\s+run\s+build", df) and "build" not in scripts:
            warns.append("RUN npm run build, but package.json has no 'build' script.")
        nm = re.search(r"^\s*FROM\s+node:(\d+)", df, re.M | re.I)
        if nm and int(nm.group(1)) < 20:
            warns.append(f"node:{nm.group(1)} is end-of-life. Use node:22-slim.")
    if root:
        for m in re.finditer(r"^\s*COPY\s+(?!--from)(.*)$", df, re.M | re.I):
            body = re.sub(r"--\S+\s*", "", m.group(1)).strip()
            if body.startswith("["):
                try:
                    toks = json.loads(body)
                except ValueError:
                    continue
            else:
                toks = body.split()
            for s in toks[:-1]:
                if any(c in s for c in "*?[") or s in (".", "./"):
                    continue
                if not (root / s).exists():
                    warns.append(f"COPY source '{s}' does not exist in the project root "
                                 f"(top-level: {', '.join(sorted(p.name for p in root.iterdir())[:15])}).")
    if root:
        for sh in find_shell_scripts(root):
            if sh.stat().st_size > 200_000 or not has_crlf(sh):
                continue
            if sh.name in df and not re.search(r"sed -i 's/\\r\$//'", df) and "dos2unix" not in df:
                warns.append(f"{sh.relative_to(root).as_posix()} has Windows (CRLF) line endings: "
                             f"inside the container its lines fail with ': not found'. Add right "
                             f"after its COPY: RUN sed -i 's/\\r$//' {sh.name}")
    if re.search(r"^\s*RUN\s+(?!.*\bapt-get\s+install\b).*\b(?:wget|curl)\s+(?:-[^\s]+\s+)*https?://", df, re.M | re.I):
        warns.append("RUN downloads something with wget/curl. Do not fetch project files "
                     "from the internet; use COPY of files that exist in the project.")
    stages = {m.lower() for m in re.findall(r"^\s*FROM\s+\S+\s+AS\s+(\S+)", df, re.I | re.M)}
    for ref in re.findall(r"--from=(\S+)", df):
        if ref.lower() not in stages and not ref.isdigit():
            warns.append(f"COPY --from={ref} but no stage named '{ref}' is defined.")
    if root and (root / "requirements.txt").is_file():
        req = (root / "requirements.txt").read_text(encoding="utf-8", errors="replace").lower()
        for srv in ("gunicorn", "uvicorn"):
            if (srv in df.lower() and srv not in req
                    and not (srv == "uvicorn" and "fastapi[standard]" in req.replace(" ", ""))):
                warns.append(f"CMD uses {srv} but it is not in requirements.txt.")
    if "pip install" in df and "--no-cache-dir" not in df:
        warns.append("pip install without --no-cache-dir (bloats the image).")
    if multi_stage:
        blocks = re.split(r"^\s*FROM\s+", df, flags=re.M | re.I)[1:]
        if len(blocks) < 2:
            warns.append("Single-stage build. Use a multi-stage build: a stage named 'builder' that "
                         "installs dependencies, then a slim final stage that copies the result "
                         "with COPY --from=builder.")
        else:
            if "--from=" not in df:
                warns.append("Multi-stage build, but nothing is copied from the builder stage with "
                             "COPY --from=builder, so the builder stage is wasted.")
            if re.search(r"pip\s+install|npm\s+(install|ci)\b", blocks[-1]):
                warns.append("The final stage runs pip/npm install again. Install in the builder stage "
                             "and copy the result with COPY --from=builder.")
        if "--prefix=/install" in df and not re.search(r"COPY\s+--from=\S+\s+/install\b", df):
            warns.append("pip installs into /install in the builder stage, but nothing copies /install "
                         "into the final stage (COPY --from=builder /install /usr/local).")
        vm = re.search(r"COPY\s+--from=\S+\s+(\S*venv\S*)\s+(\S+)", df)
        if vm:
            vsrc, vdst = vm.group(1).rstrip("/"), vm.group(2).rstrip("/")
            if vsrc != vdst:
                warns.append(f"A virtualenv cannot be moved: copy {vsrc} to the same path ({vsrc}), not {vdst}.")
            if not re.search(r"ENV\s+PATH=\S*" + re.escape(vsrc) + r"/bin", df):
                warns.append(f'The virtualenv is copied but PATH does not include it. Add: ENV PATH="{vsrc}/bin:$PATH"')
    for bad_tag in sorted({m.group(1) for m in re.finditer(r"^\s*FROM\s+(golang:[\d.]+-slim\S*)", df, re.M | re.I)}):
        warns.append(f"Image tag does not exist: {bad_tag}. Go images have no -slim variant. Use golang:1.22-alpine "
                     "(or golang:1.22) for the BUILD stage only.")
    # ---- production policy: layer order, small final image, non-root final stage, port, health ----
    flat = re.sub(r"\\\n\s*", " ", df)
    stage_blocks = re.split(r"^\s*FROM\s+", flat, flags=re.M | re.I)[1:]
    has_manifest = has_req or bool(root and (root / "package.json").is_file())
    if has_manifest:
        for i, blk in enumerate(stage_blocks, 1):
            ls = [l.strip() for l in blk.splitlines() if l.strip() and not l.strip().startswith("#")]
            copy_all = next((j for j, l in enumerate(ls)
                             if re.match(r"COPY\s+(?:--\S+\s+)*\.\s+\S+", l, re.I)), None)
            inst = next((j for j, l in enumerate(ls)
                         if re.search(r"\b(npm\s+(ci|install)\b|yarn\s+install|pnpm\s+install)|pip\s+install\b.*\s-r\s", l, re.I)), None)
            if copy_all is not None and inst is not None and copy_all < inst:
                warns.append(f"Layer order (stage {i}): COPY . . comes before the dependency install, so every "
                             "code change re-downloads all dependencies. Copy only the dependency file first "
                             "(requirements.txt or package*.json), install, and only then COPY the rest.")
    if stage_blocks:
        last = stage_blocks[-1]
        last_lines = [l.strip() for l in last.splitlines() if l.strip() and not l.strip().startswith("#")]
        img = last_lines[0].split()[0] if last_lines else ""
        users = [re.match(r"USER\s+(\S+)", l, re.I).group(1) for l in last_lines if re.match(r"USER\s+\S+", l, re.I)]
        if any(re.match(r"USER\s+", l, re.I) for l in lines) and not users:
            warns.append("The FINAL stage has no USER instruction (a USER in the builder stage does not carry over), "
                         "so the container would run as root. Add a non-root USER in the final stage.")
        elif users and users[-1].lower() in ("root", "0"):
            warns.append("The final stage switches back to root. Use a non-root USER.")
        if re.match(r"(golang|rust|maven|gradle)(:|$)", img, re.I):
            warns.append(f"The final base image {img} is a compiler image (hundreds of MB, ships the whole "
                         "toolchain). Build in it, but make the FINAL stage a minimal runtime such as alpine:3.20 "
                         "(or scratch/distroless for a static binary) and copy only the binary: "
                         "COPY --from=builder /out/app /usr/local/bin/app")
        elif (re.match(r"(python|node|ruby|php|openjdk|eclipse-temurin)(:|$)", img, re.I)
                and not re.search(r"slim|alpine|distroless|scratch|jre|busybox", img, re.I)):
            warns.append(f"The final base image {img} is large. Use a small one: python:3.12-slim or "
                         "node:22-slim (or an -alpine variant).")
        hc = re.search(r"^\s*HEALTHCHECK\s+(?!NONE\b)(.*)$", last, re.M | re.I)
        if not hc:
            warns.append("No HEALTHCHECK in the final stage. Python/Node: use the one-liner from the hints. "
                         "Alpine images (any language): HEALTHCHECK CMD wget -q -O /dev/null "
                         f"http://127.0.0.1:{TARGET_PORT}/ || exit 1 . Debian-slim images have neither curl nor wget.")
        else:
            body = hc.group(1)
            bad = r"\bcurl\b" if "alpine" in img.lower() else r"\b(curl|wget)\b"
            if re.search(bad, body):
                warns.append("The HEALTHCHECK uses curl/wget, which this slim image does not have, so the check "
                             "would always fail. Use a bash /dev/tcp check, python3 snippet, or the hints one-liner.")
            elif TARGET_PORT not in body:
                warns.append(f"The HEALTHCHECK does not probe port {TARGET_PORT}.")
    ports = [p.split("/")[0] for e in re.findall(r"^\s*EXPOSE\s+(.+)$", flat, re.M | re.I) for p in e.split()]
    if TARGET_PORT not in ports:
        warns.append(f"EXPOSE {TARGET_PORT} is required (found: {', '.join(ports) or 'no EXPOSE'}). "
                     f"The app must also listen on 0.0.0.0:{TARGET_PORT}: use the CMD from the hints.")
    return warns


# --------------------------------------------------------------------------- #
# 4. docker build
# --------------------------------------------------------------------------- #
ENV_ERRORS = (
    "failed to connect to the docker api",
    "cannot connect to the docker daemon",
    "error during connect",
    "is the docker daemon running",
)


def docker_ready() -> str | None:
    """Return None if Docker is usable, else a human-readable problem."""
    try:
        p = subprocess.run(["docker", "info"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=30)
    except FileNotFoundError:
        return "Docker CLI not found. Install Docker Desktop and reopen your terminal."
    except subprocess.TimeoutExpired:
        return "Docker did not respond. Is Docker Desktop still starting up?"
    if p.returncode != 0:
        return ("Docker is installed but the engine is not running. "
                "Start Docker Desktop, wait until it says 'Engine running', then retry.")
    return None


def docker_build(root: Path, dockerfile: Path, tag: str, tail: int = 40):
    proc = subprocess.run(
        ["docker", "build", "--progress=plain", "-t", tag, "-f", str(dockerfile), str(root)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip().splitlines()
    return proc.returncode == 0, "\n".join(out[-tail:])


# --------------------------------------------------------------------------- #
# 4b. Smoke test: does the container actually start and answer?
# --------------------------------------------------------------------------- #
def _docker(*cmd, timeout=60):
    return subprocess.run(["docker", *cmd], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def health_probe(name: str, tries: int = 8):
    """Run the image's HEALTHCHECK command inside the running container. Returns (ok, message)."""
    r = _docker("inspect", "-f", "{{json .Config.Healthcheck.Test}}", name)
    try:
        test = json.loads((r.stdout or "null").strip() or "null")
    except ValueError:
        test = None
    if not test or test[0] == "NONE":
        return True, "no HEALTHCHECK defined"
    cmd = ["sh", "-c", test[1]] if test[0] == "CMD-SHELL" else test[1:]
    last, code = "", "?"
    for _ in range(tries):
        e = _docker("exec", name, *cmd, timeout=20)
        if e.returncode == 0:
            return True, "HEALTHCHECK command succeeds inside the container"
        code = e.returncode
        last = ((e.stdout or "") + (e.stderr or "")).strip()[-400:]
        time.sleep(1)
    return False, f"the HEALTHCHECK command fails inside the running container (exit code {code}): {last}"


def smoke_test(tag: str, df: str, env_file: str | None = None,
               seconds: int = 20, probe_path: str = "/"):
    """Start the image, wait, check it is alive (and answers HTTP if it EXPOSEs a port)."""
    name = f"dockergen-smoke-{os.getpid()}"
    _docker("rm", "-f", name)
    m = re.search(r"^\s*EXPOSE\s+(\d+)", df, re.M)
    port = m.group(1) if m else None

    cmd = ["run", "-d", "--name", name]
    if env_file:
        cmd += ["--env-file", env_file]
    if port:
        cmd += ["-p", f"127.0.0.1::{port}"]
    cmd.append(tag)

    try:
        r = _docker(*cmd)
        if r.returncode != 0:
            return False, "Container could not start:\n" + (r.stderr or r.stdout).strip()[-800:]

        deadline = time.time() + seconds
        answered = False
        while time.time() < deadline:
            st = _docker("inspect", "-f", "{{.State.Running}} {{.State.ExitCode}}", name)
            running, _, code = (st.stdout or "").strip().partition(" ")
            if running != "true":
                logs = _docker("logs", "--tail", "30", name)
                return False, (f"Container exited with code {code or '?'}. Last logs:\n"
                               + ((logs.stdout or "") + (logs.stderr or "")).strip()[-1200:])
            if port:
                hp = _docker("port", name, f"{port}/tcp").stdout.strip().splitlines()
                if hp:
                    host_port = hp[0].rsplit(":", 1)[-1]
                    try:
                        urllib.request.urlopen(f"http://127.0.0.1:{host_port}{probe_path}", timeout=2)
                        answered = True
                    except urllib.error.HTTPError:
                        answered = True          # any HTTP response means the app is alive
                    except (urllib.error.URLError, OSError):
                        pass
                if answered:
                    ok_h, msg_h = health_probe(name)
                    if not ok_h:
                        return False, (f"Container is up and answering HTTP on port {port}, but {msg_h}. "
                                       "Slim images have no curl: use the python or node one-liner from the hints.")
                    return True, f"Container is up and answering HTTP on port {port}; {msg_h}."
            time.sleep(1)

        if port:
            logs = _docker("logs", "--tail", "30", name)
            return False, (f"Container is running but nothing answered on port {port} within "
                           f"{seconds}s. The app may be listening on 127.0.0.1 instead of 0.0.0.0, "
                           f"or crashing slowly. Last logs:\n"
                           + ((logs.stdout or "") + (logs.stderr or "")).strip()[-1200:])
        return True, f"Container stayed running for {seconds}s (no EXPOSE port to probe)."
    finally:
        _docker("rm", "-f", name)


# --------------------------------------------------------------------------- #
# 5. Agent loop
# --------------------------------------------------------------------------- #
def _main():
    global TARGET_PORT
    ap = argparse.ArgumentParser(description="Generate a Dockerfile with a local LLM.")
    ap.add_argument("path", type=Path, help="project directory")
    ap.add_argument("--model", default="qwen2.5-coder:7b")
    ap.add_argument("--retries", type=int, default=4, help="max fix attempts")
    ap.add_argument("--tag", default="dockergen-test:latest")
    ap.add_argument("--out", default="Dockerfile.generated",
                    help="output filename (inside project dir)")
    ap.add_argument("--no-build", action="store_true", help="skip docker build")
    ap.add_argument("--single-stage", action="store_true",
                    help="allow a plain single-stage Dockerfile (default: require multi-stage)")
    ap.add_argument("--think", choices=["auto", "on", "off"], default="auto",
                    help="reasoning mode for thinking models such as qwen3 (auto = off, faster)")
    ap.add_argument("--port", default="8080", help="port the container must EXPOSE and listen on (default 8080)")
    ap.add_argument("--no-smoke", action="store_true", help="skip the run-the-container test")
    ap.add_argument("--smoke-seconds", type=int, default=20, help="how long to wait for the app")
    ap.add_argument("--env-file", default=None,
                    help="env file passed to the smoke-test container (never baked into the image)")
    ap.add_argument("--probe-path", default="/", help="HTTP path for the smoke-test probe")
    args = ap.parse_args()

    TARGET_PORT = str(args.port)
    print("dockergen v14.4 (multi-stage, port 8080, HEALTHCHECK, deep requirements lint)")
    think_flag = {"on": True, "off": False}.get(args.think, False if THINK_MODELS.search(args.model) else None)
    multi = not args.single_stage
    root = args.path.resolve()
    if not root.is_dir():
        sys.exit(f"{root} is not a directory")
    out_file = root / args.out

    context = scan_project(root, multi)
    messages = [
        {"role": "system", "content": (SYSTEM_PROMPT if multi else SYSTEM_PROMPT_SINGLE).replace("8080", TARGET_PORT)},
        {"role": "user", "content": f"Write a Dockerfile for this project.\n\n{context}"},
    ]

    if not args.no_build:
        problem = docker_ready()
        if problem:
            sys.exit(f"\n{problem}\n(Or run with --no-build to only generate the file.)")

    best = None        # (dockerfile_text, warnings): built AND passed the smoke test
    built_only = None  # last Dockerfile that built but failed the smoke test

    for attempt in range(1, args.retries + 2):
        RESULT["attempts"] = attempt
        print(f"\n=== Attempt {attempt}: asking {args.model} ===")
        reply = chat(args.model, messages, think=think_flag)
        messages.append({"role": "assistant", "content": reply})

        df = extract_dockerfile(reply)
        if df is None:
            print("Model returned no valid Dockerfile; asking again.")
            messages.append({"role": "user", "content":
                "Your reply had no valid Dockerfile. Reply with one ```dockerfile block."})
            continue

        out_file.write_text(df, encoding="utf-8")
        print(f"Wrote {out_file}\n---\n{df}---")

        warns = static_checks(df, root, multi)
        for w in warns:
            print(f"  [lint] {w}")
        warn_text = "\n".join(f"- {w}" for w in warns)

        if args.no_build:
            if not warns:
                break
            messages.append({"role": "user", "content":
                f"The Dockerfile has these problems:\n{warn_text}\n\n"
                "Fix them. Reply with the full corrected Dockerfile in one ```dockerfile block."})
            continue

        blocking = [w for w in warns if w.startswith((
            "COPY source", "COPY --from", "RUN downloads", "Missing file", "Layer order", "EXPOSE",
            "No HEALTHCHECK", "The HEALTHCHECK", "The FINAL stage", "The final base image", "Image tag"))]
        if blocking and attempt <= args.retries:
            print("Skipping docker build: the Dockerfile is statically broken. Asking the model to fix it.")
            messages.append({"role": "user", "content":
                f"The Dockerfile is invalid:\n{warn_text}\n\n"
                "Follow the 'Detected hints' section exactly. Reply with the full corrected "
                "Dockerfile in one ```dockerfile block."})
            continue

        ok, log_tail = docker_build(root, out_file, args.tag)
        if ok:
            smoke_ok = True
            if not args.no_smoke:
                print("Build OK. Running smoke test (starting the container)...")
                smoke_ok, detail = smoke_test(args.tag, df, args.env_file,
                                              args.smoke_seconds, args.probe_path)
                print("  " + detail.replace("\n", "\n  "))
            if not smoke_ok:
                built_only = df
                print("Smoke test FAILED. Sending the container logs back to the model.")
                print("  (If the logs show a missing API key or env var, rerun with --env-file .env)")
                messages.append({"role": "user", "content":
                    "The image builds, but the container fails when started:\n\n"
                    f"{detail}\n\n"
                    + (f"Also fix these lint problems:\n{warn_text}\n\n" if warns else "")
                    + "Reply with the full corrected Dockerfile in one ```dockerfile block."})
                continue
            RESULT.setdefault("first_ok_attempt", attempt)
            if best is None or len(warns) <= len(best[1]):
                best = (df, warns)
            RESULT["lint_left"] = len(best[1])
            if not warns:
                tested = "" if args.no_smoke else " and smoke test"
                print(f"\nBuild{tested} succeeded with no lint warnings -> image {args.tag}")
                RESULT["status"] = "success"
                return
            print("Runs, but lint warnings remain. Asking the model to fix them.")
            messages.append({"role": "user", "content":
                f"The Dockerfile builds, but has these problems:\n{warn_text}\n\n"
                "Fix them. Reply with the full corrected Dockerfile in one ```dockerfile block."})
            continue

        if any(e in log_tail.lower() for e in ENV_ERRORS):
            sys.exit("\nDocker engine became unavailable (not a Dockerfile problem):\n"
                     + log_tail[-400:] + f"\nLast Dockerfile is in {out_file}")
        print("Build FAILED. Docker said:\n" + "\n".join("    " + l for l in log_tail.splitlines()[-15:]))
        print("Sending error back to the model.")
        extra = f"\n\nAlso fix these lint problems:\n{warn_text}" if warns else ""
        messages.append({"role": "user", "content":
            "docker build failed with this output (last lines):\n\n"
            f"{log_tail}{extra}\n\nReply with the full corrected "
            "Dockerfile in one ```dockerfile block."})

    if args.no_build:
        print(f"\nDone (build skipped). Output: {out_file}")
        RESULT["status"] = "generated"
        return
    if best:
        out_file.write_text(best[0], encoding="utf-8")
        print(f"\nRetry budget used up. Saved the best version that builds to {out_file}")
        RESULT["status"] = "success_with_warnings"
        print(f"Remaining lint warnings: {len(best[1])}. Review them by hand.")
        return
    if built_only:
        out_file.write_text(built_only, encoding="utf-8")
        print(f"\nIt builds, but never passed the smoke test. Saved to {out_file}")
        RESULT["status"] = "builds_not_running"
        print("Run it yourself with docker run and read the logs. "
              "If it needs env vars, re-run with --env-file .env")
        return
    sys.exit(f"Gave up: no building Dockerfile within the retry budget. "
             f"Last attempt is in {out_file}")


RESULT = {"status": "failed", "attempts": 0}


def main():
    """Run, and if DOCKERGEN_RESULT is set, write the outcome there as JSON (used by benchmark.py)."""
    t0 = time.time()
    try:
        _main()
    finally:
        path = os.environ.get("DOCKERGEN_RESULT")
        if path:
            RESULT["seconds"] = round(time.time() - t0, 1)
            Path(path).write_text(json.dumps(RESULT), encoding="utf-8")


if __name__ == "__main__":
    main()