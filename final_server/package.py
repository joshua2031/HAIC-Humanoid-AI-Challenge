"""Build the server's code and active policy bundle from the integration branch.

The server retains its own Ollama runtime, base model files and Python environment.
"""
from hashlib import sha256
from pathlib import Path
import io
import tarfile
import sys
import time

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / 'src/custom'


def package(destination):
    files = {name: ROOT/name for name in (
        'server.py', 'start_server.sh', 'with_final_server.sh', 'check.py', 'README.md')}
    for name in ('__init__.py', 'vlm.py', 'team_inference.py', 'competition_link.py', 'planner/__init__.py',
                 'planner/planner.py', 'panda/__init__.py', 'panda/policy.py',
                 'mission_4/room_v1215d.npz', 'mission_6/__init__.py', 'mission_6/strike.py',
                 'mission_6/drive.py', 'mission_6/kick.py', 'mission_6/learned_kick.py',
                 'mission_6/remote_entry.py'):
        files['code/custom/'+name] = SRC/name
    files['policies/m05_pencil/cartesian_bc.npz'] = SRC/'panda/models/cartesian_bc.npz'
    files['policies/m06_entry/entry_strike.npz'] = SRC/'mission_6/entry_strike.npz'
    with tarfile.open(destination, 'w:gz') as archive:
        manifest = []
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            item = tarfile.TarInfo(name)
            item.mode = 0o700 if name.endswith('.sh') else 0o600
            item.size, item.mtime = len(data), int(path.stat().st_mtime)
            archive.addfile(item, io.BytesIO(data))
            manifest.append(f'{sha256(data).hexdigest()}  {name}\n')
        data = ''.join(manifest).encode()
        item = tarfile.TarInfo('SHA256SUMS')
        item.size, item.mtime = len(data), int(time.time())
        archive.addfile(item, io.BytesIO(data))


if __name__ == '__main__':
    package(sys.argv[1])
