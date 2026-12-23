"""Room recognition using a real vision-language model.

M4 uses CLIP and the frozen v1217b room head for corridor and indoor views.
The competition mission disables the generic API backend. No layout files are read.
The optional CLIP download is an installation step, never part of timed execution.
"""
from __future__ import annotations

import argparse
import base64
import io
import itertools
import json
import math
import os
from pathlib import Path
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

ROOMS = ("classroom", "medical", "cafeteria")
CUSTOM_ROOT = Path(__file__).resolve().parent
ROOM_HEAD_VERSION = "v1217b"
ROOM_HEAD = CUSTOM_ROOT / "mission_4" / f"room_{ROOM_HEAD_VERSION}.npz"
ROOM_HEAD_VERSIONS = ("v1215a", "v1215b", "v1215c", ROOM_HEAD_VERSION)
ROOM_HEAD_SCALE = 0.75  # Same fusion as vision_heads/fit.py and serve.py.
# Include furniture visible from the downward head camera. Room use is inferred
# by the actual image/text encoder, without floor-material or position rules.
PROMPTS = {
    "classroom": (
        "a classroom containing wooden rectangular student desks and chairs",
        "a school classroom with a teacher desk with drawers and student desks",
        "school furniture: student desks and classroom chairs",
    ),
    "medical": (
        "a medical room with a hospital bed and a privacy curtain",
        "an infirmary with examination bed and medical furniture",
        "a hospital room with a bed",
    ),
    "cafeteria": (
        "a cafeteria with round dining tables and chairs",
        "a school canteen with food and a dining counter",
        "a dining room with round tables",
    ),
}


def model_directory() -> Path:
    path = Path(os.environ.get("HAIC_CLIP_MODEL_DIR", "models/clip")).expanduser()
    return path if path.is_absolute() else CUSTOM_ROOT / path


def assign_rooms(scores: np.ndarray) -> tuple[list[str], float]:
    """Maximum-likelihood one-to-one assignment; rows must be north to south."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (3, 3) or not np.all(np.isfinite(scores)) or np.any(scores < 0):
        raise ValueError("room scores must be a finite nonnegative 3 x 3 array")
    if np.any(scores.sum(axis=1) <= 0):
        raise ValueError("each observed room needs nonzero visual evidence")
    probability = scores / scores.sum(axis=1, keepdims=True)
    choices = [(sum(math.log(max(probability[i, label], 1e-12)) for i, label in enumerate(order)), order)
               for order in itertools.permutations(range(3))]
    choices.sort(reverse=True)
    best, order = choices[0]
    return [ROOMS[label] for label in order], float(best-choices[1][0])


def _json_object(text: str) -> dict:
    text = str(text).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1])
    begin, end = text.find("{"), text.rfind("}")
    if begin < 0 or end < begin:
        raise ValueError("VLM did not return a JSON object")
    value = json.loads(text[begin:end+1])
    if not isinstance(value, dict):
        raise ValueError("VLM response must be an object")
    return value


def validate_scores(payload: dict) -> np.ndarray:
    values = payload.get("scores", payload)
    if not isinstance(values, dict) or any(label not in values for label in ROOMS):
        raise ValueError("VLM scores must contain classroom, medical and cafeteria")
    scores = np.asarray([float(values[label]) for label in ROOMS], dtype=float)
    if not np.all(np.isfinite(scores)) or np.any(scores < 0) or scores.sum() <= 0:
        raise ValueError("VLM returned invalid room probabilities")
    return scores / scores.sum()


def load_room_head(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The saved bias already incorporates the training feature mean."""
    with np.load(path, allow_pickle=False) as head:
        if tuple(head["labels"]) != ROOMS or head["backbone"].item() != "clip-vit-base-patch32":
            raise ValueError("M4 head labels or CLIP backbone mismatch")
        weight = head["weight"].astype(np.float32)
        bias = head["bias"].astype(np.float32)
    if (weight.shape != (3, 512) or bias.shape != (3,)
            or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
        raise ValueError("invalid M4 linear head")
    return weight, bias


class RoomClassifier:
    def __init__(self, *, use_room_head=False):
        # Bare construction is also used to extract CLIP features for training.
        self._room_head = None
        self.room_head_version = None
        backend = os.environ.get("HAIC_VLM_BACKEND", "clip").lower()
        self.key = os.environ.get("HAIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.backend = "clip" if backend == "auto" else backend
        if os.environ.get("HAIC_HEADS_URL"):
            self.backend = "team_heads"
            return
        if self.backend not in {"api", "clip", "team"}:
            raise ValueError("HAIC_VLM_BACKEND must be auto, api, clip or team")
        self._model = self._processor = self._text_features = None
        if self.backend == "api":
            self.base = os.environ.get("HAIC_API_BASE", "https://api.openai.com/v1").rstrip("/")
            endpoint = urlsplit(self.base)
            if (endpoint.scheme not in {"http", "https"} or not endpoint.hostname
                    or endpoint.username is not None or endpoint.password is not None
                    or endpoint.query or endpoint.fragment):
                raise ValueError("HAIC_API_BASE must be an HTTP(S) URL without credentials, query or fragment")
            loopback = endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
            if endpoint.scheme == "http" and not loopback:
                raise ValueError("remote HAIC_API_BASE endpoints require HTTPS")
            if not self.key and not loopback:
                raise RuntimeError("set HAIC_API_KEY or OPENAI_API_KEY for the remote vision API")
        elif self.backend == "team":
            from custom.team_inference import TeamInference
            self._team = TeamInference(timeout=30)
        else:
            self._load_clip()
            if use_room_head:
                self._room_head = tuple(
                    self._torch.as_tensor(arr, device=self.device, dtype=self._text_features.dtype)
                    for arr in load_room_head(ROOM_HEAD))
                self.backend = "clip_linear"
                self.room_head_version = ROOM_HEAD_VERSION

    @property
    def has_linear_head(self) -> bool:
        # HAIC_HEADS_URL serves logits that have already been fused.
        return self.backend in {"clip_linear", "team_heads"} or self.room_head_version is not None

    def _load_clip(self):
        directory = model_directory()
        if not (directory / "config.json").is_file():
            raise RuntimeError(
                f"CLIP model missing at {directory}. Install the local model dependencies and run "
                "python custom/tools/prepare_models.py --clip before competing.")
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError("local VLM requires optional torch and transformers packages") from exc
        try:
            threads = int(os.environ.get("HAIC_VLM_THREADS", "4"))
        except ValueError as exc:
            raise ValueError("HAIC_VLM_THREADS must be an integer between 1 and 16") from exc
        if not 1 <= threads <= 16:
            raise ValueError("HAIC_VLM_THREADS must be between 1 and 16")
        torch.set_num_threads(threads)
        self._torch = torch
        self.device = os.environ.get("HAIC_DEVICE", "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("HAIC_DEVICE requests CUDA but CUDA is unavailable")
        self._processor = CLIPProcessor.from_pretrained(str(directory), local_files_only=True, use_fast=False)
        self._model = CLIPModel.from_pretrained(str(directory), local_files_only=True).to(self.device).eval()
        text = [prompt for label in ROOMS for prompt in PROMPTS[label]]
        tokens = self._processor(text=text, return_tensors="pt", padding=True)
        tokens = {name: value.to(self.device) for name, value in tokens.items()}
        with torch.inference_mode():
            features = self._model.get_text_features(**tokens)
            features = features / features.norm(dim=-1, keepdim=True)
            features = features.reshape(3, len(PROMPTS[ROOMS[0]]), -1).mean(dim=1)
            self._text_features = features / features.norm(dim=-1, keepdim=True)

    def score(self, images: list[np.ndarray]) -> tuple[np.ndarray, str]:
        if not images:
            raise ValueError("room classification requires actual camera images")
        images = [np.asarray(value, dtype=np.uint8) for value in images]
        if self.backend == "team_heads":
            from custom.linear_views import classify
            _, logits = classify("room", images[:4])
            mean = logits.mean(axis=0)
            p = np.exp(mean - mean.max())
            return p / p.sum(), "Team CLIP image/text similarity with linear head"
        if self.backend == "team":
            from custom.team_inference import encode_views
            try:
                reply = self._team.request("/v1/rooms", {"images": encode_views(images)})
            finally:
                self._team.connection.close()
            # Older team releases return plain CLIP. Never use those scores
            # to skip a view, even if their softmax confidence is high.
            version = reply.get("room_head")
            self.room_head_version = version if version in ROOM_HEAD_VERSIONS else None
            return validate_scores(reply), str(reply.get("evidence", ""))[:500]
        if self.backend == "api":
            return self._score_api(images)
        pictures = [Image.fromarray(value, "RGB") for value in images]
        batch = self._processor(images=pictures, return_tensors="pt")
        batch = {name: value.to(self.device) for name, value in batch.items()}
        with self._torch.inference_mode():
            features = self._model.get_image_features(**batch)
            features = features / features.norm(dim=-1, keepdim=True)
            logits = (features @ self._text_features.T) * self._model.logit_scale.exp()
            if self._room_head is not None:
                weight, bias = self._room_head
                logits = logits + ROOM_HEAD_SCALE * (features @ weight.T + bias)
            scores = logits.mean(dim=0).softmax(dim=-1).cpu().numpy().astype(float)
        model = f"CLIP + {ROOM_HEAD_VERSION} linear head" if self.has_linear_head else "CLIP"
        return scores, f"{model}, {len(images)} RGB view(s)"

    def _score_api(self, images: list[np.ndarray]) -> tuple[np.ndarray, str]:
        content = [{"type": "text", "text": (
            "These are camera views of ONE room in a robot simulator. Identify its use from "
            "visible furniture and objects. Candidates: classroom (student desks/blackboard), "
            "medical (hospital or examination bed/medical equipment), cafeteria (dining "
            "tables/food service). Do not infer the room from a presumed north/south location. "
            "Return JSON only: {\"scores\":{\"classroom\":0.0,\"medical\":0.0,"
            "\"cafeteria\":0.0},\"evidence\":\"visible evidence\"}. Scores are nonnegative "
            "probabilities summing to 1. If the room is poorly visible, distribute uncertainty.") }]
        for rgb in images[:4]:
            picture = Image.fromarray(rgb, "RGB")
            picture.thumbnail((768, 768))
            stream = io.BytesIO()
            picture.save(stream, format="JPEG", quality=88)
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")}})
        model = os.environ.get("HAIC_VLM_MODEL", "gpt-4.1-mini")
        payload = {"model": model, "messages": [{"role": "user", "content": content}],
                   "response_format": {"type": "json_object"}, "temperature": 0.0,
                   "max_tokens": 300}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = urllib.request.Request(
            self.base + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
            headers=headers, method="POST")
        timeout = min(90.0, max(2.0, float(os.environ.get("HAIC_API_TIMEOUT", "30"))))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                answer = json.load(response)
        except urllib.error.HTTPError as exc:
            # Never include request headers, API key or a provider's echoed request in logs.
            raise RuntimeError(f"vision API HTTP {exc.code}; verify endpoint/model/account") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError("vision API unavailable or timed out") from exc
        try:
            parsed = _json_object(answer["choices"][0]["message"]["content"])
            return validate_scores(parsed), str(parsed.get("evidence", ""))[:500]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError("vision API returned invalid classification JSON") from exc


_CLASSIFIER: RoomClassifier | None = None


def room_classifier() -> RoomClassifier:
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = RoomClassifier(use_room_head=True)
    return _CLASSIFIER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-clip", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.download_clip:
        from transformers import CLIPModel, CLIPProcessor
        target = model_directory()
        target.mkdir(parents=True, exist_ok=True)
        source = "openai/clip-vit-base-patch32"
        CLIPProcessor.from_pretrained(source).save_pretrained(target)
        CLIPModel.from_pretrained(source).save_pretrained(target)
        print(f"CLIP model saved to {target}")
    if args.self_check:
        classifier = room_classifier()
        print(f"VLM configuration ready: backend={classifier.backend}")
        if classifier.backend == "api":
            print("Configuration checked; API connectivity requires an actual image request.")
    if not args.download_clip and not args.self_check:
        parser.print_help()


if __name__ == "__main__":
    main()

