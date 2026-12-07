"""Public reading must be independent of truth and its import path."""

import json
import subprocess
import sys


def test_public_process_reads_no_truth_or_evaluation_modules(tmp_path):
    public = tmp_path / "public"
    public.mkdir()
    scene = public / "example.jsonl"
    rows = []
    for camera, base in (("A", 0), ("B", 1000)):
        for epoch in range(2):
            for index in range(5):
                rows.append({"camera": camera, "epoch": epoch, "tracklet": base + index, "bearing": [0., 0., 1.], "sigma_rad": 1e-5, "frame_time_s": float(epoch)})
    scene.write_text("".join(json.dumps(row) + "\n" for row in rows))
    truth = tmp_path / "secret_truth"
    truth.mkdir()
    poison = truth / "example.npz"
    poison.write_text("wrong truth; this file must never be read")
    code = """
import json,sys
from pathlib import Path
def guard(event,args):
    if event == "open" and isinstance(args[0],(str,bytes)):
        name=str(args[0])
        if "secret_truth" in name or "/dualstar/evaluation/" in name:
            raise AssertionError("Public process tried to read "+name)
sys.addaudithook(guard)
from dualstar.io.v3_reader import read_scene
b=read_scene(Path(sys.argv[1]))
assert not any(n.startswith('dualstar.evaluation') for n in sys.modules)
print(json.dumps({'input_hash':b.input_hash,'reasons':b.core_reasons(),'ids':b.tracklet_ids_b.tolist()}))
"""
    first = subprocess.check_output([sys.executable, "-c", code, str(scene)], text=True)
    poison.write_text("changed answer")
    second = subprocess.check_output([sys.executable, "-c", code, str(scene)], text=True)
    assert first == second
    assert json.loads(first)["ids"] == [1000, 1001, 1002, 1003, 1004]
