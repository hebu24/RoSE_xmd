"""Remove only validated LIBERO resume-smoke model/optimizer tensors."""
import collections,datetime,hashlib,json,os
from pathlib import Path
ROOT=Path.cwd();base=ROOT/'outputs/libero_resume_smoke_20261104';audit=ROOT/'artifacts/storage_cleanup_20261105';audit.mkdir(exist_ok=True)
proof=json.loads((ROOT/'artifacts/libero_deployment_20261104/resume_smoke.json').read_text());assert proof['native_resume_steps']==[3,4]
ready=json.loads((ROOT/'outputs/libero_paper_suite_20261104/DEPLOYMENT_READY.json').read_text());assert ready['status']=='ready'
paths=sorted(p for p in base.rglob('*.safetensors') if p.name in ['model.safetensors','optimizer_state.safetensors'] and not p.is_symlink())
assert len(paths)==6,len(paths)
stats={p:p.stat() for p in paths};counts=collections.Counter((s.st_dev,s.st_ino) for s in stats.values())
for p,s in stats.items():assert counts[s.st_dev,s.st_ino]==s.st_nlink,(p,s.st_nlink)
for fds in Path('/proc').glob('[0-9]*/fd'):
 try:
  for fd in fds.iterdir():
   try:s=fd.stat()
   except OSError:continue
   assert (s.st_dev,s.st_ino) not in counts,('in use',str(fd))
 except (PermissionError,FileNotFoundError):continue
rows=[];hashes={}
for p,s in stats.items():
 key=(s.st_dev,s.st_ino)
 if key not in hashes:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
  hashes[key]=h.hexdigest()
 rows.append({'path':str(p.relative_to(ROOT)),'bytes':s.st_size,'device':s.st_dev,'inode':s.st_ino,'nlink':s.st_nlink,'sha256':hashes[key],'reason':'Full-size native resume smoke passed; no formal queue dependency'})
(audit/'plan.json').write_text(json.dumps(rows,indent=2))
for p,s in stats.items():
 current=p.stat();assert (current.st_ino,current.st_size,current.st_mtime_ns)==(s.st_ino,s.st_size,s.st_mtime_ns)
 p.unlink()
unique={(s.st_dev,s.st_ino):s.st_size for s in stats.values()}
result={'time':datetime.datetime.now().astimezone().isoformat(),'entries':len(rows),'unique_inodes':len(unique),'unique_logical_bytes':sum(unique.values()),'deleted':rows}
(audit/'deleted.json').write_text(json.dumps(result,indent=2));(base/'CLEANED_20261105.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='deleted'}))
