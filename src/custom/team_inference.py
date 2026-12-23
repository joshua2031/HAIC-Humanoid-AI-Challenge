"""M4 room classification through the team's loopback SSH tunnel."""
import base64
import io
import json
import os
from http.client import HTTPConnection, HTTPException, RemoteDisconnected
from urllib.parse import urlsplit


class TeamInference:
    def __init__(self, timeout=3.0, *, reconnect=True):
        if reconnect:
            from custom.competition_link import reconnect_if_closed
            reconnect_if_closed()
        origin = urlsplit(os.environ.get("HAIC_TEAM_INFERENCE_URL", ""))
        try:
            port = origin.port
        except ValueError as exc:
            raise ValueError("Invalid team inference port") from exc
        if (origin.scheme != "http" or origin.hostname != "127.0.0.1" or port is None
                or origin.username is not None or origin.path not in ("", "/")
                or origin.query or origin.fragment):
            raise ValueError("HAIC_TEAM_INFERENCE_URL must be a loopback HTTP port forwarded over SSH")
        self.connection = HTTPConnection(origin.hostname, port, timeout=timeout)

    def request(self, path, payload):
        if path != "/v1/rooms":
            raise ValueError("Only M4 room classification uses the team inference endpoint")
        try:
            packet = json.dumps(payload, allow_nan=False)
            for attempt in range(2):
                try:
                    self.connection.request("POST", path, packet, {"Content-Type": "application/json"})
                    reply = self.connection.getresponse()
                    break
                except (RemoteDisconnected, BrokenPipeError, ConnectionResetError):
                    self.connection.close()
                    if attempt:
                        raise
            content = reply.read(64_001)
            if reply.status != 200 or len(content) > 64_000:
                self.connection.close()
                raise RuntimeError(f"Team inference failed on {path} (HTTP {reply.status})")
            result = json.loads(content)
            if not isinstance(result, dict):
                raise ValueError("Expected an inference response object")
            return result
        except (HTTPException, OSError, ValueError) as exc:
            self.connection.close()
            raise RuntimeError(f"Team inference unavailable on {path}: {type(exc).__name__}") from exc


def encode_views(images):
    from PIL import Image

    encoded = []
    for rgb in images[:4]:
        with Image.fromarray(rgb, "RGB") as picture, io.BytesIO() as stream:
            picture.thumbnail((768, 768))
            picture.save(stream, format="PNG")
            encoded.append(base64.b64encode(stream.getvalue()).decode("ascii"))
    return encoded

