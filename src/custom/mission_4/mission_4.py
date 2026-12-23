#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import os
import sys
import time

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.common import AutonomousMission
from custom.mission_4.door_nav import follow
from custom.mission_4.survey import Y as DOORS_NORTH_TO_SOUTH, SLOTS, visible, waypoint
from custom.vlm import ROOMS, assign_rooms, room_classifier
from mission_api import MissionResult, run_standalone

# Door coordinates are public geometry; the room labels are inferred from images.
FRONT_CONFIDENCE = 0.95
CAFE_CONFIDENCE = 0.90
SURVEY_YAWS = (0.0, 0.40, -0.40)
OUTSIDE_X = 17.30  # Public door plane x=18.00. Keep the pelvis in the corridor.
OUTSIDE_HEAD = "v1217b"
OUTSIDE_CUTOFF = .95
CONFIRM_CUTOFF = .80


def corridor_decision(scores, earlier):
    """Use two distinct strong predictions only to confirm a real third view."""
    p = np.asarray(scores, dtype=float)
    if (p.shape != (3,) or not np.isfinite(p).all() or p.min() < 0
            or not np.isclose(p.sum(), 1., atol=1e-5)):
        raise ValueError("Expected three normalized VLM scores")
    top = int(p.argmax())
    certain = {int(np.argmax(s)) for s in earlier if s is not None
               and float(np.max(s)) >= OUTSIDE_CUTOFF}
    if top in certain:
        return "conflict", OUTSIDE_CUTOFF
    if p[top] >= OUTSIDE_CUTOFF:
        return "outside", OUTSIDE_CUTOFF
    if len(certain) == 2:
        return ("confirmed" if p[top] >= CONFIRM_CUTOFF else "uncertain"), CONFIRM_CUTOFF
    return "uncertain", OUTSIDE_CUTOFF


def visit_indices(request, y):
    if request is None:
        north, _, south = DOORS_NORTH_TO_SOUTH
        return (0, 1, 2) if abs(y-north) <= abs(y-south) else (2, 1, 0)
    if not isinstance(request, (list, tuple)) or len(request) != 3 or any(
        request.count(slot) != 1 for slot in SLOTS
    ):
        raise ValueError("Mission 4 needs each door exactly once")
    return tuple(SLOTS.index(name) for name in request)


def nearby_order(y):
    """Greedy public door order for the two-view practice run, with a third fallback."""
    remaining = list(range(3))
    order = []
    while remaining:
        nearest = min(remaining, key=lambda i: abs(DOORS_NORTH_TO_SOUTH[i]-y))
        remaining.remove(nearest)
        order.append(nearest)
        y = DOORS_NORTH_TO_SOUTH[nearest]
    return tuple(order)


class LayoutChanged(Exception):
    """All observations taken before a respawn have expired."""


class Mission4(AutonomousMission):
    MISSION = 4
    RGB = "/camera/color/image_raw"

    def navigate(self, x, y, yaw=None, timeout=120., tolerance=.12):
        deadline = time.monotonic() + timeout
        self._same_layout()
        try:
            done = follow(self, np.array([x, y], float), yaw, timeout, tolerance,
                          DOORS_NORTH_TO_SOUTH)
            self._same_layout()
            if done is not None:
                return done
            self.log("[M4 nav] using general navigator for remaining distance")
            return super().navigate(x, y, yaw, max(0., deadline-time.monotonic()), tolerance)
        finally:
            self.stop()

    def _same_layout(self):
        if self.respawns != self._layout:
            raise LayoutChanged()

    def _prime_camera(self):
        # Allow DDS discovery during the approach. No room is scored en route.
        from sensor_msgs.msg import Image
        from rosgraph_msgs.msg import Clock
        self.latest(self.RGB, Image, timeout=0.)
        self.latest("/clock", Clock, timeout=0.)

    def _frame_after_stop(self, timeout=3.0):
        # The shared image reader also checks the simulator clock. Discard any
        # frame cached before settling, even if it is still within its age limit.
        end = time.monotonic() + timeout
        with self._sensor_condition:
            previous = self._sensor_messages.get(self.RGB)
        while time.monotonic() < end:
            self._same_layout()
            with self._sensor_condition:
                ready = self._sensor_condition.wait_for(
                    lambda: self._sensor_messages.get(self.RGB) is not previous,
                    timeout=min(.35, max(0., end-time.monotonic())))
                if not ready:
                    continue
                msg = self._sensor_messages[self.RGB]
            if previous is not None and previous.header.stamp == msg.header.stamp:
                previous = msg
                continue
            previous = msg
            image = self.image(timeout=.2)
            self._same_layout()
            if image is not None:
                return image
        self.log(f"[mission 4] no fresh RGB after {timeout:.1f}s, "
                 f"publishers={self.count_publishers(self.RGB)}, cached={previous is not None}")
        return None

    def _capture(self, x, door_y, yaw, timeout, frame_timeout=3.0):
        self._same_layout()
        # A corridor image does not require a pinpoint stop. The dedicated
        # pose check below remains stricter than the clearance from the wall.
        tolerance = .18 if x == OUTSIDE_X else .10
        ok = self.navigate(x, door_y, yaw=yaw, timeout=timeout, tolerance=tolerance)
        self._same_layout()
        if not ok:
            return None
        self.stop()
        time.sleep(0.25)
        image = self._frame_after_stop(timeout=frame_timeout)
        self._same_layout()
        return None if image is None else image.copy()

    def _observe(self, classifier, index, previous=None):
        """Stop after one confident front view, unless the whole assignment needs a recheck."""
        door_y = DOORS_NORTH_TO_SOUTH[index]
        recheck = previous is not None
        probe_front = not recheck and (getattr(classifier, "has_linear_head", False)
                                       or classifier.backend == "team")
        x = 18.85 if recheck else 18.65
        pictures, attempts, valid = [], [], []
        decision = "recheck" if recheck else "fixed"
        confidence = None
        front_top1 = cutoff = None
        first = None
        for yaw in SURVEY_YAWS:
            attempts.append(yaw)
            image = self._capture(x, door_y, yaw, timeout=55 if pictures else 120)
            if image is None:
                if probe_front and yaw == 0.0:
                    decision = "missing_front"
                continue
            pictures.append(image)
            valid.append(yaw)
            if probe_front and yaw == 0.0:
                first = classifier.score(pictures)
                self._same_layout()
                if not classifier.has_linear_head:
                    continue
                confidence = float(np.max(first[0]))
                front_top1 = ROOMS[int(np.argmax(first[0]))]
                # Only the verified v1215c head was evaluated at the lower cutoff.
                cutoff = (CAFE_CONFIDENCE if front_top1 == "cafeteria"
                          and getattr(classifier, "room_head_version", None) == "v1215c"
                          else FRONT_CONFIDENCE)
                if confidence >= cutoff:
                    decision = "front"
                    break
                decision = "low_confidence"
        if not pictures:
            attempts.append(0.0)
            image = self._capture(x, door_y, 0.0, timeout=20, frame_timeout=4.0)
            if image is None:
                raise RuntimeError(f"no valid camera frames at y={door_y:.2f}")
            pictures.append(image)
            valid.append(0.0)
        # The head and CLIP logits are averaged before softmax. Do not vote
        # across already normalized per-image probabilities.
        if recheck:
            # Conflicting labels need a fresh vote, without the disputed frame.
            pictures = (previous + pictures)[-4:]
        if first is not None and len(pictures) == 1:
            scores, evidence = first
        else:
            scores, evidence = classifier.score(pictures)
        self._same_layout()
        observation = dict(slot=SLOTS[index], decision=decision, front_confidence=confidence,
                           front_top1=front_top1, front_cutoff=cutoff,
                           room_head=getattr(classifier, "room_head_version", None),
                           yaw_attempts=attempts, valid_yaws=valid)
        self.log(f"[mission 4] {SLOTS[index]} y={door_y:.2f} decision={decision} "
                 f"front={confidence} views={len(valid)} scores={scores}")
        return pictures, scores, evidence, observation

    def _from_corridor(self, classifier, index, earlier, last):
        """Check line of sight from the current estimate, then use only RGB to classify."""
        self._same_layout()
        pose = self.position()
        if pose is None:
            return None
        target = waypoint(pose, index, last)
        if target is not None:
            if target[0] == OUTSIDE_X:
                return None
            if not self.navigate(*target, timeout=85., tolerance=.16):
                return None
        self.stop()
        time.sleep(.17)
        pose = self.position()
        if not visible(pose, index):
            return None
        image = self._frame_after_stop()
        if image is None or not visible(self.position(), index):
            return None
        p, evidence = classifier.score([image])
        self._same_layout()
        version = getattr(classifier, "room_head_version", None)
        decision, cutoff = corridor_decision(p, earlier)
        top, confidence = ROOMS[int(np.argmax(p))], float(np.max(p))
        self.log(f"[mission 4] long view {SLOTS[index]} from {np.round(pose, 2)} "
                 f"{top} p={confidence:.4f} {decision}")
        if version != OUTSIDE_HEAD or not classifier.has_linear_head or decision not in ("outside", "confirmed"):
            return None
        trace = dict(slot=SLOTS[index], pose=pose, decision=decision, mode="long",
                     room_head=version, confidence=confidence, cutoff=cutoff,
                     top=top, scores=np.asarray(p).tolist())
        obs = dict(slot=SLOTS[index], decision=decision, front_confidence=confidence,
                   front_top1=top, front_cutoff=cutoff, room_head=version,
                   yaw_attempts=[pose[2]], valid_yaws=[pose[2]], corridor=trace)
        return [image], p, evidence, obs

    def _at_door(self, classifier, index, earlier, last=False):
        """Require a fresh image at each inspected door."""
        version = getattr(classifier, "room_head_version", None)
        # The team backend advertises the active head in each inference reply.
        if version != OUTSIDE_HEAD and not (classifier.backend == "team" and version is None):
            return self._observe(classifier, index)
        distant = self._from_corridor(classifier, index, earlier, last)
        if distant is not None:
            return distant
        y = DOORS_NORTH_TO_SOUTH[index]
        image = self._capture(OUTSIDE_X, y, 0., timeout=120)
        self._same_layout()
        pose = self.position()
        trace = dict(slot=SLOTS[index], x=OUTSIDE_X, pose=pose, decision="missing")
        if image is not None:
            # Public localization must still place the robot at the correct door.
            if (pose is None or abs(pose[0]-OUTSIDE_X) > .28
                    or abs(pose[1]-y) > .25 or abs(pose[2]) > .22):
                trace["decision"] = "misaligned"
            else:
                p, evidence = classifier.score([image])
                self._same_layout()
                version = getattr(classifier, "room_head_version", None)
                decision, cutoff = corridor_decision(p, earlier)
                if version != OUTSIDE_HEAD or not classifier.has_linear_head:
                    decision = "unverified_head"
                top, confidence = ROOMS[int(np.argmax(p))], float(np.max(p))
                trace.update(decision=decision, room_head=version, confidence=confidence,
                             cutoff=cutoff, top=top, scores=np.asarray(p).tolist())
                if decision in ("outside", "confirmed"):
                    obs = dict(slot=SLOTS[index], decision=decision, front_confidence=confidence,
                               front_top1=top, front_cutoff=cutoff, room_head=version,
                               yaw_attempts=[0.], valid_yaws=[0.], corridor=trace)
                    self.log(f"[mission 4] {SLOTS[index]} {decision} {top} p={confidence:.4f}")
                    return [image], p, evidence, obs
        self.log(f"[mission 4] {SLOTS[index]} corridor {trace['decision']}, inspecting inside")
        pictures, scores, evidence, obs = self._observe(classifier, index)
        obs["corridor"] = trace
        return pictures, scores, evidence, obs

    def _survey(self, classifier, order, *, allow_pair=False):
        # Store evidence in descending world y order regardless of the movement order.
        pair = None
        all_views, scores, evidence = [None]*3, [None]*3, [None]*3
        observations = []
        for sequence, index in enumerate(order):
            last = sequence == (1 if allow_pair else 2)
            all_views[index], scores[index], evidence[index], obs = self._at_door(
                classifier, index, scores, last=last or sequence == 2)
            observations.append(obs)
            if allow_pair and len(observations) == 2:
                from custom.mission_4.two_view import decide
                self._same_layout()
                answer, pair = decide(scores, observations, order)
                self._same_layout()
                if answer is not None:
                    inferred = order[2]
                    pair["inferred_slot"] = SLOTS[inferred]
                    pair["inferred_room"] = answer[inferred]
                    # Keep both evidence and per-image scores null for an unseen door.
                    self.log(f"[mission 4] two views, {SLOTS[inferred]} inferred "
                             f"{answer[inferred]}, pair score={pair['score']:.4f}")
                    return self._deliver(classifier, answer, scores, evidence, observations, None, pair)
                self.log(f"[mission 4] need third observation: {pair['reason']}")
        matrix = np.asarray(scores)
        answer, margin = assign_rooms(matrix)
        winners = np.argmax(matrix, axis=1)
        duplicates = [i for i, win in enumerate(winners) if np.sum(winners == win) > 1]
        if margin < 0.45 or duplicates:
            sorted_scores = np.sort(matrix, axis=1)
            index = min(duplicates or range(3), key=lambda i: sorted_scores[i, -1] - sorted_scores[i, -2])
            prior = [] if duplicates else all_views[index]
            _, matrix[index], evidence[index], obs = self._observe(classifier, index, prior)
            observations.append(obs)
            answer, margin = assign_rooms(matrix)
        return self._deliver(classifier, answer, list(matrix), evidence, observations, margin, pair)

    def _deliver(self, classifier, answer, scores, evidence, observations, margin, pair):
        # Never assume that the last inspected door is the classroom.
        target_y = DOORS_NORTH_TO_SOUTH[answer.index("classroom")]
        self._same_layout()
        arrived = self.navigate(18.70, target_y, yaw=0.0, timeout=120, tolerance=0.10)
        self._same_layout()
        if not arrived:
            raise RuntimeError("Classroom delivery was not reached")
        detail = "two views" if margin is None else f"assignment log-margin={margin:.3f}"
        self.log(f"[mission 4] north -> south: {answer}, {detail}")
        values = [None if row is None else np.asarray(row).tolist() for row in scores]
        extra = {} if pair is None else {"pair_decision": pair}
        return self.result(rooms=answer, vlm_backend=classifier.backend,
                           vlm_scores=values, evidence=evidence,
                           assignment_log_margin=margin, observations=observations, **extra)

    def run(self) -> MissionResult:
        try:
            self.begin(4)
            self._prime_camera()
            classifier = room_classifier()
            if classifier.backend == "api":
                return self.fail("M4 requires local practice CLIP or the authorized team VLM")
            requested = self.params.get("room_order")
            # "Visit" means all three. "Prioritize" gives an ordered search
            # with conditional completion after two independent identifications.
            practice = (os.environ.get("HAIC_M4_PRACTICE_TWO") == "1"
                        and requested is None and classifier.backend == "clip_linear")
            allow_pair = practice or self.params.get("room_priority") is True
            for _ in range(3):
                self._layout = self.respawns
                pose = self.position()
                if pose is None:
                    return self.fail("Localization unavailable for the room survey")
                order = nearby_order(pose[1]) if practice else visit_indices(requested, pose[1])
                try:
                    return self._survey(classifier, order, allow_pair=allow_pair)
                except LayoutChanged:
                    self.stop()
                    if hasattr(self, "_grid"):
                        self._grid.obstacles.clear()
                    self.log("[mission 4] respawn, clearing all views and restarting room survey")
                    # Keep an explicit user's visit order even if the labels change.
                    deadline = time.monotonic()+10
                    time.sleep(0.7)
                    while self.position() is None and time.monotonic() < deadline:
                        time.sleep(0.1)
            return self.fail("No complete room survey after respawns")
        finally:
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission4))
