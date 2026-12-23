"""Run the one-touch actor over the team's SSH loopback connection."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import time
import numpy as np

from custom.mission_6 import learned_kick
from custom.mission_6.strike import Strike
from custom.team_inference import TeamInference


class RemoteEntry(Strike):
    def __init__(self, path):
        super().__init__(path)  # Local calibration for the approach and target bounds.
        self.checksum = learned_kick.digest(path)
        self.client = TeamInference(timeout=.25)
        self.last_reply_at = -np.inf
        self.prepared = None

    def prepare(self, now, sample):
        """Request phase zero while still standing. This never publishes a target."""
        if self.prepared is None:
            self.prepared = RemoteSwing(self)
        return self.prepared.prepare(now, sample)

    def take_swing(self, start):
        swing, self.prepared = self.prepared or RemoteSwing(self), None
        swing.origin = start
        return swing

    def cancel_preparation(self):
        swing, self.prepared = self.prepared, None
        if swing is not None:
            swing.close()

    def close(self):
        self.cancel_preparation()
        self.client.connection.close()

    def warmup(self):
        """Probe the server before walking. Never send a probe as a joint command."""
        for attempt in range(3):
            try:
                self.predict(0., np.zeros(38, dtype=np.float32))
                return attempt + 1
            except RuntimeError as exc:
                if attempt == 2 or not isinstance(exc.__cause__, OSError):
                    raise
                # A timed-out HTTP connection cannot carry another request.
                self.client.connection.close()
                time.sleep(.05 * (attempt + 1))

    def refresh_if_idle(self):
        """Renew an idle connection while stopped, before timing the goalkeeper."""
        self.cancel_preparation()
        # The release closes idle HTTP sockets at 30 s. A long approach can
        # otherwise leave a stale connection for the first 20 ms of the kick.
        if time.monotonic() - self.last_reply_at < 20.:
            return
        self.client.connection.close()
        try:
            self.predict(0., np.zeros(38, dtype=np.float32))
        except RuntimeError as exc:
            if not isinstance(exc.__cause__, OSError):
                raise
            self.client.connection.close()
            # This is a speculative probe. The swing itself still needs
            # fresh server feedback from real sensors before it can start.

    def reference_at(self, elapsed):
        phase = min(240., elapsed * 250.)
        i = min(239, int(phase))
        return (1.-(phase-i))*self.reference[i] + (phase-i)*self.reference[i+1]

    def predict(self, elapsed, obs):
        if not np.isfinite(elapsed) or not 0 <= elapsed <= self.setup.duration + .1:
            raise ValueError('Invalid swing time')
        if np.shape(obs) != (38,) or not np.isfinite(obs).all():
            raise ValueError('Invalid entry observation')
        start = time.monotonic()
        reply = self.client.request('/v1/m06/entry', {
            'observation': np.asarray(obs).tolist(), 'elapsed': float(elapsed)
        })
        received = time.monotonic()
        self.roundtrip = received - start
        if reply.get('motion_sha256') != self.checksum:
            raise RuntimeError('Entry checkpoint mismatch')
        q = np.asarray(reply.get('action'), dtype=float)
        if q.shape != (29,) or not np.isfinite(q).all():
            raise ValueError('Invalid entry joint targets')
        ref = self.reference_at(elapsed)
        if np.any(np.abs(q-ref) > 3*self.scale + 1e-6):
            raise ValueError('Entry targets outside calibrated residual range')
        self.last_reply_at = received
        return q


class RemoteSwing:
    """Overlap at most two requests and sample only the freshest valid residual."""
    MAX_AGE = .10

    @classmethod
    def fresh(cls, now, sent):
        # The ROS clock has integer nanoseconds. For example, .68 - .58 in
        # binary floating point is slightly larger than 100 ms.
        return 0. <= round(now - sent, 9) <= cls.MAX_AGE

    def wait_for_reply(self, t, last, sent, since_send):
        """Permit a short wait for an in-flight reply without replaying a target."""
        if not self.pending:
            return False
        if not sent:
            return t < .075 and since_send < .12
        return 0. <= t-last < .055 and since_send < .070

    def __init__(self, model):
        self.model = model
        # Each HTTP connection has exactly one owner while a request is in flight.
        self.peer = copy(model)
        # Never open or change an SSH tunnel during the timed swing.
        self.peer.client = TeamInference(timeout=.25, reconnect=False)
        self.worker = ThreadPoolExecutor(max_workers=2)
        self.pending = {}
        self.latest = None
        self.origin = 0.
        self.last_request = -.020
        self.requests = 0
        self.late = 0
        self.max_age = 0.

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.peer.close()

    def prepare(self, now, sample):
        """Keep the sensor timestamp separate from the motion phase at rest."""
        self._update(now, 0., sample)
        return self.latest is not None and 0. <= round(now-self.latest[0], 9) <= .060

    def _update(self, now, phase, sample):
        for actor, (sent, future, requested_phase) in list(self.pending.items()):
            if not future.done():
                continue
            del self.pending[actor]
            try:
                output = future.result()
            except RuntimeError as exc:
                # A missing packet may be covered by the other connection.
                # Never hide a mismatched checkpoint or malformed output.
                if not isinstance(exc.__cause__, (OSError, TimeoutError)):
                    raise
                self.late += 1
                continue
            if actor.roundtrip > self.MAX_AGE or not self.fresh(now, sent):
                self.late += 1
                continue
            if self.latest is None or sent > self.latest[0]:
                delta = output - actor.reference_at(requested_phase)
                self.latest = sent, delta
        if len(self.pending) < 2 and now-self.last_request >= .019:
            actor = self.model if self.model not in self.pending else self.peer
            obs = learned_kick.observation(phase, 'left', 1.2, *sample, self.model.setup)
            self.pending[actor] = (now, self.worker.submit(actor.predict, phase, obs), phase)
            self.last_request = now
            self.requests += 1

    def target(self, t, sample):
        now = self.origin + t
        self._update(now, t, sample)
        # Never start a swing without a valid server response. Never replay
        # an old absolute joint pose or queue stale sensor packets behind it.
        if self.latest is None:
            return None
        sent, delta = self.latest
        if not self.fresh(now, sent):
            return None
        self.max_age = max(self.max_age, round(now-sent, 9))
        return self.model.reference_at(t) + delta
