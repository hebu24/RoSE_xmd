"""Let a queued continuation start only after its predecessor releases its checkpoint lock."""
import fcntl
import json
from pathlib import Path
import sys
import time

out = Path("/grogu/user/buh/outputs/rose-paper-dec10")
job, method = sys.argv[1:]
assert job.isdigit() and method in ("dit", "ip_random")
receipt = out / "manual-dec19" / (job + ".json")
while not receipt.is_file():
    time.sleep(15)
r = json.loads(receipt.read_text())
last = (out / method / "checkpoints/last").resolve(strict=True)
assert r["job"] == job and r["method"] == method and r["checkpoint"] == str(last)
assert r["step"] == json.loads((last / "training_state/training_step.json").read_text())["step"]
with (out / (method + ".lock")).open("a") as f:
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
print(method, r["step"], "ready for dependent training")
