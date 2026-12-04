"""Run a clean, non-editable installation and a loopback student streaming test."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]


class Worker(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if (self.path != "/v1/chat/completions" or request["model"] != "install-check"
                or not request["stream"] or request["messages"][-1]["content"] != "Hello"):
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for word in ("install ", "verified"):
            event = {"id": "check", "model": "install-check", "created": 0,
                     "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": {"content": word}}]}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def exercise():
    import httpx
    import socket
    import uvicorn

    cli = Path(sys.executable).with_name("tokenflow.exe" if os.name == "nt" else "tokenflow")
    subprocess.run([cli, "--help"], check=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), Worker) as worker, socket.socket() as listener:
        threading.Thread(target=worker.serve_forever, daemon=True).start()
        listener.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config("tokenflow.main:app", loop="asyncio"))
        gateway = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        gateway.start()
        try:
            with httpx.Client(base_url=base, trust_env=False, timeout=5) as client:
                for _ in range(100):
                    if server.started or not gateway.is_alive():
                        break
                    time.sleep(.1)
                client.get("/healthz").raise_for_status()
                response = client.post("/v1/workers", json={
                    "name": "fixture", "base_url": f"http://127.0.0.1:{worker.server_port}",
                    "metadata": {"model": "install-check"}})
                response.raise_for_status()
                for _ in range(100):
                    if client.get("/v1/models").json()["data"]:
                        break
                    time.sleep(.1)
                env = dict(os.environ, OPENAI_BASE_URL=base + "/v1", OPENAI_API_KEY="local-test")
                result = subprocess.run([sys.executable, ROOT / "examples/student_chat.py",
                                         "install-check", "Hello"], env=env, text=True,
                                        stdout=subprocess.PIPE, check=True, timeout=20)
                if result.stdout.strip() != "install verified":
                    raise RuntimeError(f"Unexpected stream: {result.stdout!r}")
        finally:
            server.should_exit = True
            gateway.join(timeout=10)
            worker.shutdown()


def verify_install():
    with tempfile.TemporaryDirectory(prefix="tokenflow fresh ") as temp:
        work = Path(temp)
        env_dir = work / "venv"
        subprocess.run([sys.executable, "-m", "venv", env_dir], check=True)
        python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        # Build from the distributable sources without writing build files into the checkout.
        source = work / "source"
        shutil.copytree(ROOT / "src", source / "src", ignore=shutil.ignore_patterns("*.egg-info", "__pycache__"))
        for name in ("README.md", "pyproject.toml"):
            shutil.copy2(ROOT / name, source / name)
        subprocess.run([python, "-m", "pip", "install", str(source), "openai>=2,<3"], cwd=work, check=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("TOKENFLOW_", "OPENAI_"))}
        env.update(TOKENFLOW_WORKER_HEALTH_INTERVAL_SECONDS="0.2", NO_PROXY="127.0.0.1,localhost")
        subprocess.run([python, "-I", __file__, "--installed"], cwd=work, env=env, check=True, timeout=90)
    print("Fresh install, worker registration, model discovery and SDK stream passed.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--installed"]:
        exercise()
    else:
        verify_install()
