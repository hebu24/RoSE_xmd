import datetime,json,re
from pathlib import Path
root=Path.cwd();result={}
for parent in ['outputs/maniskill_paper_suite_20261102','outputs/dit_stc_20261102','outputs/libero_paper_suite_20261104']:
 base=root/parent
 for f in sorted(list(base.glob('*/status.json'))+list(base.glob('lane*.status.json'))):
  s=json.loads(f.read_text())
  if s.get('state')=='PIPELINE_DONE':continue
  entry={k:s.get(k) for k in ['state','stage','task','gpu','pid','supervisor_pid','updated']};entry['processes']={}
  for key in ['supervisor_pid']+(['pid'] if s.get('state')=='RUNNING' else []):
   pid=s.get(key)
   if not pid:continue
   proc=Path('/proc')/str(pid);entry['processes'][key]={'pid':pid,'exists':proc.exists(),'cmdline':(proc/'cmdline').read_bytes().replace(b'\x00',b' ').decode()[:280] if proc.exists() else None}
  logfile=f.parent/(str(s.get('stage'))+'.log')
  if logfile.exists() and s.get('state')=='RUNNING':
   with logfile.open('rb') as stream:stream.seek(max(0,logfile.stat().st_size-4000));tail=stream.read().decode(errors='replace')
   entry['log_mtime']=datetime.datetime.fromtimestamp(logfile.stat().st_mtime).astimezone().isoformat();entry['log_tail']=tail[-1000:]
   epochs=re.findall(r'Epoch (\d+):',tail);steps=re.findall(r'(\d+)/300000',tail)
   if epochs:entry['epoch']=int(epochs[-1])
   if steps:entry['training_iteration']=int(steps[-1])
  result[str(f.relative_to(root))]=entry
result['libero_flags']={name:(root/'outputs/libero_paper_suite_20261104'/name).exists() for name in ['DEPLOYMENT_READY.json','MANISKILL_COMPLETE.json']}
result['checked_at']=datetime.datetime.now().astimezone().isoformat()
print(json.dumps(result,indent=2))
