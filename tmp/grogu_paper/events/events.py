"""Bridge durable Slurm events to one local Codex invocation at a time."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
OPS=HERE.parent
REPO=OPS.parent.parent
UNIT="rose-paper-grogu-event-handler.service"
DB=HERE/"completions-dec20.sqlite3"
CODEX=Path.home()/".local/bin/codex"
def connect():
    db=sqlite3.connect(DB,timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS config (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("""CREATE TABLE IF NOT EXISTS events (
        id TEXT PRIMARY KEY, payload TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0,
        retry_at INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0)""")
    return db

def get(db,key,default=None):
    row=db.execute("SELECT value FROM config WHERE id=?",(key,)).fetchone()
    return json.loads(row[0]) if row else default

def put(db,key,data):
    db.execute("INSERT OR REPLACE INTO config VALUES (?,?)",(key,json.dumps(data)))

def record(db,event):
    db.execute("INSERT OR IGNORE INTO events(id,payload) VALUES (?,?)",(event["key"],json.dumps(event)))

def poll(db):
    now=int(time.time())
    with db:
        if get(db,"floor") is None: put(db,"floor",now)
    prior=get(db,"sample",{})
    request=dict(prior,floor=get(db,"floor"),cursor=prior.get("cursor",get(db,"floor")),probe=get(db,"probe"))
    try:
        subprocess.run([sys.executable,str(OPS/"connection.py")],check=True,capture_output=True,timeout=48)
        proc=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","-o","ServerAliveInterval=10",
                             "-o","ServerAliveCountMax=2","-S","/tmp/rose-dec10-%C","grogu",
                             "/grogu/user/buh/envs/rose-paper-dec10-ms/.venv/bin/python /home/buh/rose-paper-dec10/ops/repair-dec20/completions.py"],
                            input=json.dumps(request),capture_output=True,check=True,text=True,timeout=110)
        sample=json.loads(proc.stdout)
        with db:
            for e in sample["events"]: record(db,e)
            put(db,"sample",dict(cursor=sample["cursor"],logs=sample["logs"],activity=sample.get("activity",{}),initialized=True))
            put(db,"outage",None)
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        print("Slurm observer failed:",type(exc).__name__,flush=True)
        with db:
            since=get(db,"outage") or now
            put(db,"outage",since)
    if db.execute("SELECT 1 FROM events WHERE done=0 AND retry_at<=? LIMIT 1",(now,)).fetchone():
        subprocess.run(["systemctl","--user","start","--no-block",UNIT],check=True,timeout=20)

def handle(db):
    rows=db.execute("SELECT id,payload,attempts FROM events WHERE done=0 AND retry_at<=? ORDER BY rowid LIMIT 1",(int(time.time()),)).fetchall()
    # A test delivery can never consume or impersonate a real event.
    for probe in (True,False):
        batch=[(k,json.loads(v),a) for k,v,a in rows if (json.loads(v)["kind"]=="trigger-test")==probe]
        if not batch: continue
        stamp="latest-probe" if probe else "latest-event"
        f=HERE/(stamp+".json")
        f.write_text(json.dumps([e for _,e,_ in batch],indent=2)+"\n")
        try:
            if probe:
                output=HERE/(stamp+".md")
                token="ROSE_EVENT_OK_"+batch[0][1]["job"]
                subprocess.run([str(CODEX),"exec","-C",str(REPO),"-s","read-only","--ephemeral","--color","never",
                                "-o",str(output),"Reply with exactly "+token+". No tools or other actions."],check=True,timeout=180)
                if output.read_text().strip()!=token: raise RuntimeError("trigger test missing receipt")
            else:
                env=dict(os.environ,ROSE_EVENT_FILE=str(f))
                subprocess.run([str(OPS/"patrol.sh")],cwd=REPO,env=env,check=True,timeout=10200)
        except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
            print("Handler failed, events retained:",type(exc).__name__,flush=True)
            with db:
                for key,_,n in batch:
                    db.execute("UPDATE events SET attempts=attempts+1,retry_at=? WHERE id=?",
                               (int(time.time())+min(3600,120*2**min(n,5)),key))
        else:
            with db:
                db.executemany("UPDATE events SET done=?,attempts=attempts+1 WHERE id=?",
                               [(int(time.time()),key) for key,_,_ in batch])
            print("Delivered:",", ".join(key for key,_,_ in batch),flush=True)

if __name__=="__main__":
    os.umask(0o077)
    db=connect()
    if sys.argv[1]=="watch":
        while True:
            poll(db)
            time.sleep(60)
    elif sys.argv[1]=="handle":
        handle(db)
    elif sys.argv[1]=="probe" and sys.argv[2].isdecimal():
        with db: put(db,"probe",sys.argv[2])
    else:
        sys.exit("expected watch, handle or probe JOB")
