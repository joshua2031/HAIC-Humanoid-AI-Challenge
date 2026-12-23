"""Two-room M4 decision. Only measured room scores enter the pair classifier."""
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import numpy as np

from custom.vlm import ROOMS

ORDERED = tuple(permutations(range(3), 2))
RECHECK = len(ORDERED)
WEIGHTS = Path(__file__).with_name("pair_v1217b.npz")
MIN_SINGLE = .95
MIN_PAIR = .97
HEAD = "v1217b"


def features(a, b):
    """Two distributions plus their 3 x 3 interaction. No pose or door index."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (3,) or b.shape != (3,):
        raise ValueError("Expected two 3-class predictions")
    for v in (a,b):
        if not np.isfinite(v).all() or v.min()<0 or not np.isclose(v.sum(), 1., atol=1e-5):
            raise ValueError("Invalid VLM distribution")
    return np.r_[a, b, np.outer(a,b).ravel()]


@lru_cache(maxsize=1)
def load(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as ckpt:
        if (tuple(ckpt["labels"]) != ROOMS or ckpt["head"].item()!=HEAD
                or not np.array_equal(ckpt["ordered"],ORDERED)):
            raise ValueError("Incompatible pair model")
        w, b = ckpt["weight"].astype(float), ckpt["bias"].astype(float)
        if w.shape!=(7,15) or b.shape!=(7,) or not (np.isfinite(w).all() and np.isfinite(b).all()):
            raise ValueError("Invalid pair weights")
        return w,b


def predict(a, b, model):
    """Require independent agreement with both single views before inferring the last name."""
    w, bias = model
    z = w @ features(a,b) + bias
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    winner = int(probs.argmax())
    first, second = int(np.argmax(a)), int(np.argmax(b))
    if first==second:
        reason="duplicate"
    elif min(max(a),max(b)) < MIN_SINGLE:
        reason="weak_single"
    elif winner==RECHECK:
        reason="model_recheck"
    elif ORDERED[winner]!=(first,second):
        reason="disagreement"
    elif probs[winner]<MIN_PAIR:
        reason="weak_pair"
    else:
        reason="accepted"
    return dict(reason=reason, winner=winner, score=float(probs[winner]),
                ordered=[ROOMS[first],ROOMS[second]], probabilities=probs.tolist())


def decide(scores, observations, order):
    """Require clean views or a strong close-up supporting a borderline corridor view."""
    if len(observations)!=2 or sorted(order)!=[0,1,2]:
        return None, dict(reason="incomplete")
    from custom.mission_4.survey import SLOTS
    if [obs["slot"] for obs in observations] != [SLOTS[i] for i in order[:2]]:
        return None, dict(reason="slot_mismatch")
    confirmed=[]
    for obs in observations:
        door=obs.get("corridor",{})
        single=(obs.get("decision")=="outside" and door.get("decision")=="outside")
        close=(obs.get("decision")=="front" and door.get("decision")=="uncertain"
               and door.get("confidence",0.)>=.90
               and door.get("top")==obs.get("front_top1")
               and obs.get("front_confidence",0.)>=MIN_SINGLE)
        angles=obs.get("valid_yaws", [])
        valid = (len(angles)==1 and abs(angles[0])<=.59 if door.get("mode")=="long"
                 else angles==[0.])
        if (obs.get("room_head")!=HEAD or door.get("room_head")!=HEAD
                or not valid or not (single or close)):
            return None, dict(reason="unverified_view")
        if close:
            confirmed.append(obs["slot"])
    i,j,k = order
    try:
        record = predict(scores[i], scores[j], load())
    except (OSError, KeyError, ValueError, TypeError, EOFError):
        return None, dict(reason="unavailable")
    record["confirmed_closeups"]=confirmed
    if record["reason"]!="accepted":
        return None, record
    answer=[None]*3
    answer[i], answer[j] = record["ordered"]
    answer[k] = next(name for name in ROOMS if name not in record["ordered"])
    return answer, record
