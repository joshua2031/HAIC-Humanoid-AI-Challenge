"""Check real team services using synthetic inputs, without ROS or a simulator."""
from pathlib import Path
import sys
import os
import numpy as np

root = Path(__file__).resolve().parent
src = root/'code' if (root/'code/custom').is_dir() else root.parent/'src'
sys.path.insert(0, str(src))
from custom.planner.planner import plan, ollama_status
from custom.mission_6.strike import Strike
from custom.panda.policy import CartesianPolicy
from custom.vlm import room_classifier


def check():
    assert os.environ.get('HAIC_M6_STRIKE') == 'entry'
    assert os.environ.get('HAIC_VLM_BACKEND') == 'team'
    assert os.environ.get('HAIC_PLANNER_BACKEND') == 'local'
    print(ollama_status()['model'], flush=True)
    result = plan('Perform mission 1 at (16.7544, 12.2909). Then mission 2 with the green cone. Then mission 3. Then mission 4 visiting the south, middle, and north doors in that order. Then mission 5. Then mission 6.')
    print('Qwen:', result, flush=True)
    assert result == [(1, {'goal':[16.7544,12.2909]}),(2, {'color':'green'}),3,(4,{'room_order':['south','middle','north']}),5,6]
    vision = room_classifier()
    for n in (1,3):
        scores,_ = vision.score([np.full((80,120,3), 30*i, np.uint8) for i in range(n)])
        assert vision.room_head_version == 'v1215d' and np.isclose(sum(scores),1.)
    print('M4', vision.room_head_version, '1 and 3 images OK',flush=True)
    local = src/'custom'
    arm, foot = (local/'panda/models/cartesian_bc.npz',local/'mission_6/entry_strike.npz')
    if src == root/'code':
        arm, foot = root/'policies/m05_pencil/cartesian_bc.npz', root/'policies/m06_entry/entry_strike.npz'
    m5 = CartesianPolicy(arm)
    for closed in (True, False):
        action = m5.act([.01, -.01, .03, 0., -.01, .05], closed)
        assert action.shape == (7,) and np.isfinite(action).all()
        assert (action[-1] > 0) == closed
    print('M5 local Cartesian BC OK', flush=True)
    m6 = Strike(foot)
    rng = np.random.default_rng(16)
    for t in np.linspace(0., m6.setup.duration, 50):
        obs = np.clip(rng.normal(size=38), -4, 4).astype(np.float32)
        actual = m6.predict(t, obs)
        assert actual.shape == (29,) and np.isfinite(actual).all()
    print('M6 local one-touch 50 x 29 outputs OK')

if __name__ == '__main__':
    check()
