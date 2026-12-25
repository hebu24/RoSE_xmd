from pathlib import Path
import fcntl,hashlib,json,os,shutil
root=Path('/grogu/user/buh/outputs/rose-paper-dec10')
stash=Path('/scratch/buh/rose-original-dec20')
stash.mkdir(mode=0o700,exist_ok=True)
assert shutil.disk_usage(stash).free>65*1024**3
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for m in ['dp','stc','dit','ip_random']:
 with (root/f'{m}.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  ck=root/m/'checkpoints'; keep={ck.joinpath(k).resolve(strict=True) for k in ['best','last']}
  for p in sorted(ck.glob('[0-9]*/pretrained_model/model.safetensors')):
   if p.parents[1] in keep:continue
   dst=stash/p.relative_to(root)
   dst.parent.mkdir(parents=True,exist_ok=True)
   srcstat=p.stat()
   if not dst.exists():
    tmp=dst.with_suffix('.partial');shutil.copyfile(p,tmp);tmp.replace(dst)
   sig=digest(dst)
   assert sig==digest(p) and p.stat()==srcstat or (p.stat().st_size==srcstat.st_size and p.stat().st_mtime_ns==srcstat.st_mtime_ns and sig==digest(p))
   record=p.with_name('offloaded-dec20.json')
   record.write_text(json.dumps({'node':'grogu-4-23','path':str(dst),'sha256':sig,'bytes':srcstat.st_size}))
   p.unlink()
  print(m,shutil.disk_usage(root).free,flush=True)
