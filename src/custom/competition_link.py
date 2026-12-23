"""Connect the web planner and mission clients to Team 16's release.

Called from the official planner entry point in the runner process. Nothing
is launched at import time. All forwards are loopback-only and owned by this
process. No SSH key or cluster configuration belongs in the submission.
"""

import atexit
import hashlib
import json
import os
import socket
import subprocess
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
MODEL = "qwen3.5:4b"
DIGEST = "e0b8c85c75aad2573ff49bec177ebb1013772fba665a53d64c04266439a2222d"
FILES = {
    "room_sha256": "mission_4/room_v1217b.npz",
}
LOCAL_PENCIL_SHA256 = "7824696cbdfcdf4de106468f3c123ddae6c28b3c8333a54824faf0c0f63cc9f1"
LOCAL_KICK_SHA256 = "90958df8a19f25405aee959be652e4a6f5832d650cb4a4f35042fda4df48bd35"
# The existing Ollama release stays in place. A separate process loads
# our submitted room head for the lifetime of this SSH connection only.
REMOTE = (
    "set -e; if ! curl -fsS --max-time 3 http://127.0.0.1:33616/api/version >/dev/null; "
    'then bash "$HOME/final_server/start_server.sh"; fi; '
    'cd "$HOME/room_v1217b_41b72753"; sha256sum -c --quiet SHA256SUMS; '
    'exec "$HOME/lab7_20261210/.venv/bin/python" -Bu serve.py '
)


def port(url):
    given = urlsplit(url)
    if (
        given.scheme != "http"
        or given.hostname != "127.0.0.1"
        or not given.port
        or given.username is not None
        or given.path not in ("", "/")
        or given.query
        or given.fragment
    ):
        raise ValueError("Team services require a loopback HTTP port")
    return given.port


def get(local_port, path):
    client = HTTPConnection("127.0.0.1", local_port, timeout=3)
    try:
        client.request("GET", path)
        response = client.getresponse()
        data = response.read(64001)
        if response.status != 200 or len(data) > 64000:
            raise RuntimeError("Unexpected response from the team service")
        result = json.loads(data)
        if not isinstance(result, dict):
            raise TypeError("Invalid team service metadata")
        return result
    finally:
        client.close()


def check(llm, inference):
    info = get(inference, "/health")
    if (info.get("release"), info.get("status"), info.get("room_head")) != (
        "gpu_rooms",
        "ready",
        "v1217b",
    ):
        raise RuntimeError("Expected the Team 16 GPU room service")
    for key, path in FILES.items():
        if info.get(key) != hashlib.sha256((ROOT / path).read_bytes()).hexdigest():
            raise RuntimeError(f"Server checkpoint mismatch for {path}")
    models = get(llm, "/api/tags").get("models", [])
    if not any(m.get("name") == MODEL and m.get("digest") == DIGEST for m in models):
        raise RuntimeError("Unexpected Team 16 planner model")


def open_link():
    with socket.socket() as a, socket.socket() as b:
        for sock in (a, b):
            sock.bind(("127.0.0.1", 0))
        llm, inference = a.getsockname()[1], b.getsockname()[1]
    process = subprocess.Popen(
        [
            "ssh",
            "-T",
            "-o",
            "ControlPath=none",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=30",
            "-o",
            "LogLevel=ERROR",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-L",
            f"127.0.0.1:{llm}:127.0.0.1:33616",
            "-L",
            f"127.0.0.1:{inference}:127.0.0.1:{inference}",
            "gpu-team16",
            REMOTE + str(inference),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    return process, (llm, inference)


class Link:
    def __init__(self):
        self.process = self.ports = None

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            process.stdin.close()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    def connect(self, timeout=300):
        # Respect the team's pre-established tunnel, including non-default ports.
        llm = os.environ.get("HAIC_OLLAMA_HOST")
        inference = os.environ.get("HAIC_TEAM_INFERENCE_URL")
        if self.ports is None and llm and inference:
            pair = port(llm), port(inference)
            check(*pair)
            return pair
        if self.process is not None and self.process.poll() is None:
            try:
                check(*self.ports)
                return self.ports
            except (OSError, HTTPException):
                self.close()
        self.close()
        self.process, self.ports = open_link()
        try:
            deadline = time.monotonic() + timeout
            attempts = 1
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    if attempts >= 3:
                        break
                    # An overloaded team gateway may drop a handshake before
                    # authentication. No mission has started at this point.
                    self.close()
                    attempts += 1
                    self.process, self.ports = open_link()
                    continue
                try:
                    check(*self.ports)
                    return self.ports
                except FileNotFoundError:
                    raise
                except (OSError, HTTPException) as error:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Team 16 services did not start in time") from error
                    time.sleep(0.4)
            raise RuntimeError("Team 16 SSH connection closed. Check the gpu-team16 alias and release")
        except BaseException:
            self.close()
            raise


_link = Link()
atexit.register(_link.close)


def reconnect_if_closed():
    """Repair only a tunnel we opened, between missions and before any targets."""
    if _link.ports is not None and (_link.process is None or _link.process.poll() is not None):
        configure(timeout=90)


def configure(timeout=300):
    pencil = ROOT / "panda/models/cartesian_bc.npz"
    if hashlib.sha256(pencil.read_bytes()).hexdigest() != LOCAL_PENCIL_SHA256:
        raise RuntimeError("Local M5 Cartesian BC checkpoint mismatch")
    kick = ROOT / "mission_6/entry_strike.npz"
    if hashlib.sha256(kick.read_bytes()).hexdigest() != LOCAL_KICK_SHA256:
        raise RuntimeError("Local M6 kick checkpoint mismatch")
    llm, inference = _link.connect(timeout=timeout)
    os.environ.update(
        HAIC_TEAM_INFERENCE_URL=f"http://127.0.0.1:{inference}",
        HAIC_OLLAMA_HOST=f"http://127.0.0.1:{llm}",
        HAIC_OLLAMA_MODEL=MODEL,
        HAIC_PLANNER_BACKEND="local",
        HAIC_VLM_BACKEND="team",
        HAIC_M6_STRIKE="entry",
    )
    for key in (
        "HAIC_HEADS_URL",
        "HAIC_M4_PRACTICE_TWO",
        "HAIC_M6_MOTION",
        "HAIC_M6_KICK",
        "HAIC_M6_STRATEGY",
    ):
        os.environ.pop(key, None)
    print(
        "[team16] Qwen + M4 v1217b verified on GPU server. M5 Cartesian BC and M6 kick on local CPU",
        flush=True,
    )
