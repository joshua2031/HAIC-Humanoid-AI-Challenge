"""Run the team's vision model and action policies on the server."""
import base64
import io
import json
import os
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import numpy as np

DEPLOYMENT = Path(__file__).resolve().parent
POLICIES = DEPLOYMENT / "policies"
os.environ["HAIC_VLM_BACKEND"] = "clip"
os.environ.pop("HAIC_HEADS_URL", None)
os.environ["HAIC_CLIP_MODEL_DIR"] = str(DEPLOYMENT / "models/vlm/clip-vit-b32")
os.environ["HAIC_DEVICE"] = "cuda"

from custom.mission_6.learned_kick import OBS, digest
from custom.mission_6.strike import Strike
from custom.panda.policy import CartesianPolicy
from custom.vlm import RoomClassifier, ROOM_HEAD_VERSION, ROOM_HEAD
from PIL import Image

pencil = CartesianPolicy(POLICIES / "m05_pencil/cartesian_bc.npz")
kick_path = POLICIES / "m06_entry/entry_strike.npz"
kick = Strike(kick_path)
kick_hash = digest(kick_path)
room_classifier = RoomClassifier(use_room_head=True)
room_lock = Lock()


def vector(value, size):
    data = np.asarray(value, dtype=np.float32)
    if data.shape != (size,) or not np.isfinite(data).all():
        raise ValueError(f"Expected {size} finite inputs")
    return data


def score_room(payload):
    frames = payload["images"]
    if not isinstance(frames, list) or not 1 <= len(frames) <= 4:
        raise ValueError("Expected 1–4 camera views")
    images = []
    for frame in frames:
        with Image.open(io.BytesIO(base64.b64decode(frame, validate=True))) as image:
            if image.format not in {"JPEG", "PNG"} or max(image.size) > 768:
                raise ValueError("Expected JPEG or PNG at up to 768 pixels per side")
            images.append(np.asarray(image.convert("RGB")))
    with room_lock:
        scores, evidence = room_classifier.score(images)
    return {"scores": dict(zip(("classroom", "medical", "cafeteria"), map(float, scores))),
            "evidence": evidence, "model": "openai/clip-vit-base-patch32", "room_head": ROOM_HEAD_VERSION,
            "device": room_classifier.device}


def predict(path, payload):
    if path == "/v1/rooms":
        return score_room(payload)
    if path == "/v1/m05/action":
        closed = payload["closed"]
        if not isinstance(closed, bool):
            raise ValueError("Expected a boolean for the gripper")
        return {"action": pencil.act(vector(payload["error"], 6), closed).tolist()}
    if path == "/v1/m06/entry":
        elapsed = float(payload["elapsed"])
        obs = vector(payload["observation"], OBS)
        if np.max(np.abs(obs)) > 4:
            raise ValueError("Observation outside entry range")
        q = kick.predict(elapsed, obs)
        return {"action": q.tolist(), "motion_sha256": kick_hash}
    raise ValueError("Unsupported inference endpoint")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def setup(self):
        super().setup()
        self.connection.settimeout(30)
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def reply(self, status, result):
        packet = json.dumps(result, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(packet)))
        self.end_headers()
        self.wfile.write(packet)

    def log_message(self, fmt, *args):
        if len(args) < 2 or str(args[1]) != "200":
            super().log_message(fmt, *args)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"release": "final_server", "status": "ready",
                             "kick_sha256": kick_hash, "m6": "entry",
                             "room_sha256": digest(ROOM_HEAD), "room_head": ROOM_HEAD_VERSION,
                             "pencil_sha256": digest(POLICIES / "m05_pencil/cartesian_bc.npz")})
        else:
            self.close_connection = True
            self.reply(404, {"error": "unknown endpoint"})

    def do_POST(self):
        if self.path not in {"/v1/rooms", "/v1/m05/action", "/v1/m06/entry"}:
            self.close_connection = True
            self.reply(404, {"error": "unknown endpoint"})
            return
        start = time.perf_counter()
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4_000_000:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            result = predict(self.path, payload)
        except (TypeError, KeyError, ValueError) as exc:
            self.close_connection = True
            self.reply(400, {"error": str(exc)[:180]})
        except Exception as exc:
            print(f"{self.path}: {type(exc).__name__}: {exc}", flush=True)
            self.close_connection = True
            self.reply(500, {"error": "inference failed, see server log"})
        else:
            result["inference_ms"] = (time.perf_counter() - start) * 1000
            self.reply(200, result)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 33617), Handler).serve_forever()
