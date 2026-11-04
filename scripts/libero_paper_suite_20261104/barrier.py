"""Local cross-host barrier; no policy training until every ManiSkill worker is done."""
import datetime,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REMOTE='/home/hebu/code/RoSE_xmd'

def main():
    paths=['LiftPegUpright-v1','PokeCube-v1']
    local=json.loads((ROOT/'outputs/maniskill_paper_suite_20261102/PickCube-v1/status.json').read_text())
    script='import json,pathlib; r=pathlib.Path('+repr(REMOTE)+'); print(json.dumps([json.loads((r/"outputs/maniskill_paper_suite_20261102"/t/"status.json").read_text()) for t in '+repr(paths)+']))'
    proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lab-takeshi',REMOTE+'/.venv/bin/python','-'],input=script,text=True,capture_output=True,timeout=45,check=True)
    states=[local]+json.loads(proc.stdout)
    ready=all(s.get('state')=='PIPELINE_DONE' for s in states)
    report={'time':datetime.datetime.now().astimezone().isoformat(),'ready':ready,'states':[{k:s.get(k) for k in ['task','state','stage']} for s in states]}
    audit=ROOT/'artifacts/libero_deployment_20261104/barrier.json';audit.write_text(json.dumps(report,indent=2))
    if ready:
        target=REMOTE+'/outputs/libero_paper_suite_20261104/MANISKILL_COMPLETE.json'
        command='import pathlib,json; p=pathlib.Path('+repr(target)+'); p.parent.mkdir(parents=True,exist_ok=True); p.write_text('+repr(json.dumps(report,indent=2))+')'
        subprocess.run(['ssh','-o','BatchMode=yes','lab-takeshi',REMOTE+'/.venv/bin/python','-'],input=command,text=True,timeout=45,check=True)
    print(json.dumps(report))

if __name__=='__main__':main()
