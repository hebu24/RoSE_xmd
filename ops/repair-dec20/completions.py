"""Read terminal training events. Runs on the login node and never creates files."""
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path("/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20")
TRAIN = re.compile(r"rose-(?:repair-[\w-]+|paper-(?:repaired-[\w-]+|train-[\w-]+)|ms-(?:joint|stc|ip|dit|train|stpm)-[\w-]+)$")
FAILED = {"FAILED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL","PREEMPTED","CANCELLED","BOOT_FAIL","DEADLINE"}

def collect(prior):
    now = int(time.time())
    events = {}
    handoff = ROOT/"microbatch-handoff.json"
    planned = json.loads(handoff.read_text()) if handoff.is_file() else {}
    allocation_file = ROOT / "blackwell-allocations.json"
    allocations = json.loads(allocation_file.read_text()) if allocation_file.exists() else {}
    def scheduled_handoff(method, step):
        previous = allocations.get(method, {})
        return step in (planned.get(method), previous.get("previous_step")) or step in previous.get("retired_steps", [])
    def add(key, kind, job, name, detail):
        events[key] = dict(key=key,kind=kind,job=job,name=name,detail=detail)
    for p in ROOT.glob("terminal-*"):
        if p.suffix == ".next" or p.stat().st_mtime < prior["floor"]: continue
        fields = p.read_text().split()
        if len(fields) != 3:
            continue
        method, step, status = fields
        if scheduled_handoff(method, step):
            continue
        job = step.split("-")[0]
        kind = "training-completed" if status=="0" else "training-interrupted"
        add(f"{method}|{step}",kind,job,method,"worker exit "+status)
    # A wall time or node failure can prevent the worker's EXIT trap from running.
    start = datetime.fromtimestamp(max(prior["floor"],prior["cursor"]-86400)).strftime("%Y-%m-%dT%H:%M:%S")
    # A full output volume can prevent the receipt while the parent stays live.
    parents = {"4278751", "4278753"} | {v["parent"] for v in allocations.values()}
    steps = subprocess.check_output(["sacct", "-nP", "-j", ",".join(sorted(parents)),
        "-o", "JobIDRaw,JobName%80,State%60,ExitCode,End"], text=True, timeout=40)
    for row in steps.splitlines():
        jid, name, state, code, end = row.split("|")[:5]
        if not re.fullmatch(r"\d+\.\d+", jid) or jid.split(".")[0] not in parents or not name.startswith("rose-repair-"):
            continue
        state = state.split()[0]
        if state not in FAILED | {"COMPLETED"} or end < start:
            continue
        parent, number = jid.split(".")
        method = name.removeprefix("rose-repair-")
        step = f"{parent}-{number}"
        key = f"{method}|{step}"
        if not scheduled_handoff(method, step) and key not in events:
            kind = "training-completed" if state == "COMPLETED" and code == "0:0" else "training-interrupted"
            add(key, kind, parent, method, f"step {number} {state} {code}")
    rows = subprocess.check_output(["sacct","--duplicates","-XnP","-S",start,"-u","buh",
                         "-o","JobIDRaw,JobName%110,State%60,ExitCode,End"],text=True,timeout=40)
    for row in rows.splitlines():
        job,name,state,code,end=row.split("|")[:5]
        state=state.split()[0].rstrip("+")
        if job==prior.get("probe") and state=="COMPLETED" and code=="0:0":
            add("test|"+job,"trigger-test",job,name,"Slurm probe")
            continue
        if name == "rose-ms-train-review":
            continue
        if not TRAIN.fullmatch(name) or state not in FAILED|{"COMPLETED"}:continue
        if name.startswith("rose-repair-"):
            method=name.removeprefix("rose-repair-")
            if scheduled_handoff(method, f"{job}-batch"):
                continue
            if any(v["job"]==job and v["name"]==method for v in events.values()):continue
        kind="training-completed" if state=="COMPLETED" and code=="0:0" else "training-interrupted"
        add("slurm|"+job+"|"+end,kind,job,name,state+" "+code)
    return dict(events=list(events.values()),cursor=now,logs={},activity={})

if __name__=="__main__":
    print(json.dumps(collect(json.load(sys.stdin))))
