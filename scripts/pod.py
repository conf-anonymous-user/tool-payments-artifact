"""Start, check and stop the RunPod GPU pod that serves a model with vLLM.

Reads RUNPOD_API_KEY from the environment. The vLLM endpoint key is generated here, kept in
.pod/<model>.json (mode 600, ignored by git) and never printed.

    python scripts/pod.py up qwen3-8b       # create the pod and wait until the model answers
    python scripts/pod.py env qwen3-8b      # print the shell lines that point the client at it
    python scripts/pod.py down qwen3-8b     # terminate the pod
"""

import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.runpod.io/v2"
STATE = Path(__file__).resolve().parent.parent / ".pod"
IMAGE = "vllm/vllm-openai:v0.36.0"  # the version of the first runs
GPUS = ("NVIDIA A100-SXM4-80GB", "NVIDIA A100 80GB PCIe", "NVIDIA H100 80GB HBM3")
COMMON = [
    "--host",
    "0.0.0.0",
    "--port",
    "8000",
    "--max-model-len",
    "32768",
    "--enable-auto-tool-choice",
    "--gpu-memory-utilization",
    "0.92",
]

MODELS = {
    "qwen3-8b": {
        "hf": "Qwen/Qwen3-8B",
        "args": ["--tool-call-parser", "hermes"],
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    },
    "qwen3-8b-think": {
        "hf": "Qwen/Qwen3-8B",
        "args": ["--tool-call-parser", "hermes"],
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
    },
    "gpt-oss-20b": {
        "hf": "openai/gpt-oss-20b",
        "args": ["--tool-call-parser", "openai"],
        "extra_body": {},
    },
    "mistral-7b": {
        "hf": "mistralai/Mistral-7B-Instruct-v0.3",
        "args": [
            "--tool-call-parser",
            "mistral",
            "--tokenizer-mode",
            "mistral",
            "--config-format",
            "mistral",
            "--load-format",
            "mistral",
        ],
        "extra_body": {},
    },
}


def request(method: str, path: str, body=None):
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("RUNPOD_API_KEY is not set")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{API}{path}",
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            text = r.read().decode()
            return r.status, json.loads(text) if text else None
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:500]


def state_file(model: str) -> Path:
    return STATE / f"{model}.json"


def save(model: str, state: dict):
    STATE.mkdir(exist_ok=True)
    path = state_file(model)
    path.write_text(json.dumps(state))
    path.chmod(0o600)


def load(model: str) -> dict:
    return json.loads(state_file(model).read_text())


def up(model: str):
    config = MODELS[model]
    if state_file(model).exists():
        raise SystemExit(f"a pod for {model} is recorded already; run down first")
    endpoint_key = secrets.token_urlsafe(32)
    cmd = ["serve", config["hf"], *COMMON, *config["args"], "--api-key", endpoint_key]
    for gpu in GPUS:
        body = {
            "name": f"wice-{model}",
            "image": IMAGE,
            "gpu": {"id": gpu, "count": 1},
            "disk": 80,
            "ports": ["8000/http"],
            "cloud": "SECURE",
            "entrypoint": ["vllm"],
            "cmd": cmd,
        }
        status, pod = request("POST", "/pods", body)
        if status in (200, 201, 202):
            break
        print(f"{gpu}: HTTP {status}: {pod}", file=sys.stderr)
    else:
        raise SystemExit("no GPU type could be rented")
    save(model, {"id": pod["id"], "gpu": gpu, "key": endpoint_key})
    url = f"https://{pod['id']}-8000.proxy.runpod.net/v1"
    print(f"pod {pod['id']} on {gpu}; waiting for the model to load", flush=True)
    deadline = time.time() + 40 * 60
    while time.time() < deadline:
        time.sleep(20)
        try:
            req = urllib.request.Request(
                f"{url}/models",
                headers={
                    "Authorization": f"Bearer {endpoint_key}",
                    "User-Agent": "wice-client/0.1",
                },
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                served = json.loads(r.read())["data"][0]["id"]
                print(f"serving {served}", flush=True)
                return
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError):
            continue
    raise SystemExit("the model did not come up within 40 minutes; check the pod logs")


def env(model: str):
    state = load(model)
    print(f"export WICE_BASE_URL=https://{state['id']}-8000.proxy.runpod.net/v1")
    print(
        f"export WICE_API_KEY=$(python3 -c \"import json;print(json.load(open('{state_file(model)}'))['key'])\")"
    )
    print(f"export WICE_EXTRA_BODY='{json.dumps(MODELS[model]['extra_body'])}'")


def down(model: str):
    state = load(model)
    status, body = request("DELETE", f"/pods/{state['id']}")
    if status not in (200, 204):
        raise SystemExit(f"terminate failed: HTTP {status}: {body}")
    state_file(model).unlink()
    print(f"terminated pod {state['id']}")


def show(model: str):
    state = load(model)
    status, pod = request("GET", f"/pods/{state['id']}")
    if isinstance(pod, dict):
        pod = {k: pod.get(k) for k in ("id", "status", "desiredStatus", "gpu", "costPerHr")}
    print(status, pod)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in MODELS:
        raise SystemExit(__doc__)
    {"up": up, "env": env, "down": down, "show": show}[sys.argv[1]](sys.argv[2])
