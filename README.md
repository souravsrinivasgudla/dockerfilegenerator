# Dockerfile Generator

Generate, lint, build, and smoke-test Dockerfiles for existing projects using a local Ollama model.

The project provides three tools:

- `generate_dockerfile.py` - sends project context to an Ollama model, generates a Dockerfile, and retries when builds or smoke tests fail.
- `agent.py` - uses tool-calling to explore the project, write Dockerfiles, build images, and verify containers before finishing.
- `benchmark.py` - runs one or more models against sample projects and records the results.

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- Docker Desktop or Docker Engine
- Ollama running locally at `http://localhost:11434`
- An Ollama model such as `qwen2.5-coder:7b` or `llama3.2`

Install the Python dependency:

```powershell
pip install -r requirements.txt
```

Start Ollama and pull a model:

```powershell
ollama serve
ollama pull qwen2.5-coder:7b
```

Make sure Docker is running:

```powershell
docker info
```

## Generate a Dockerfile

Run the generator against a project directory:

```powershell
python generate_dockerfile.py C:\path\to\project --model qwen2.5-coder:7b
```

The generated file is written to `Dockerfile.generated` inside the project directory.

Useful options:

```powershell
python generate_dockerfile.py C:\path\to\project --retries 4
python generate_dockerfile.py C:\path\to\project --single-stage
python generate_dockerfile.py C:\path\to\project --no-build
python generate_dockerfile.py C:\path\to\project --no-smoke
python generate_dockerfile.py C:\path\to\project --env-file C:\path\to\.env
python generate_dockerfile.py C:\path\to\project --probe-path /health
```

## Use the Tool-Calling Agent

The agent explores the project through restricted file tools and validates Dockerfiles through Docker:

```powershell
python agent.py C:\path\to\project --model qwen2.5-coder:7b
```

Show tool activity:

```powershell
python agent.py C:\path\to\project --model qwen2.5-coder:7b --verbose
```

The agent refuses to read secret-looking files such as `.env`, private keys, certificates, credentials, and package registry authentication files.

## Run Benchmarks

Create the sample projects:

```powershell
python benchmark.py --init
```

Run all initialized projects against one or more models:

```powershell
python benchmark.py --models llama3.2 qwen2.5-coder:7b --runs 3
```

Limit the benchmark to selected projects:

```powershell
python benchmark.py --models llama3.2 --only flask_basic fastapi_app --runs 3
```

Benchmark output is written to `bench_results/`:

- `results.md` - Markdown summary
- `results.csv` - machine-readable summary
- `<model>/<project>/runN.Dockerfile` - generated Dockerfile for each run
- `<model>/<project>/runN.log` - generator and Docker output for each run

Sample projects are stored in `bench_projects/`. Both benchmark folders are ignored by Git.

## Status Values

Benchmarks use these result statuses:

| Status | Meaning |
| --- | --- |
| `success` | Docker image built and passed the smoke test with no lint warnings |
| `success_with_warnings` | Docker image and smoke test passed, but lint warnings remain |
| `builds_not_running` | Docker image built but the container did not pass the smoke test |
| `generated` | Dockerfile was generated while Docker build was skipped |
| `failed` | No working Dockerfile was produced |
| `timeout` | The benchmark run exceeded its time limit |

## Notes

- Environment values should be supplied with `--env-file`; they are passed to the smoke-test container and are not baked into the generated image.
- The output Dockerfile is a generated artifact. Review it before production use.
