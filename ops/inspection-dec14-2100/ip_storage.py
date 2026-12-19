"""Lossless storage for inactive IP input shards; restore the canonical files before training."""
import fcntl,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
ops=Path(__file__).resolve().parents[1]
out=Path('/grogu/user/buh/outputs/rose-paper-dec10')
visit=out/'inspection-20261214T2100'
data=Path('/grogu/user/buh/data/rose-paper-dec10')
source=data/'source/libero10_500_train'
archive=visit/'ip-input-deltas'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,obj):
 tmp=p.with_suffix('.next');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,p)
def command(*args):return subprocess.check_output(args,text=True).strip()
def inputs(name):
 return {n:h for h,n in [l.split('  ',1) for l in (ops/(name+'.sha256')).read_text().splitlines()]}
def basis_for(p):
 return data/'refmix_train'/p.relative_to(source)
def reconstruct(p,row,dest,scratch):
 basis=basis_for(p);patch=archive/row['delta']
 assert sha(basis)==row['basis_sha256'] and sha(patch)==row['delta_sha256']
 shutil.copyfile(basis,dest)
 batch=scratch/'restore.batch'
 subprocess.run(['zstd','-q','-d','-f',str(patch),'-o',str(batch)],check=True)
 subprocess.run(['rsync','-I','--read-batch='+str(batch),str(dest)],check=True)
 assert dest.stat().st_size==row['bytes'] and sha(dest)==row['sha256']
def verify_offsite_shard(p,expected):
 manifest=read(archive/'manifest.json');row=manifest[str(p.relative_to(data))]
 assert row['sha256']==expected and read(archive/'offloaded.json')['manifest']==sha(archive/'manifest.json')
 with tempfile.TemporaryDirectory(prefix='rose-ip-verify-') as tmp:
  scratch=Path(tmp);reconstruct(p,row,scratch/'shard',scratch)
 return expected
def main(mode):
 archive.mkdir(exist_ok=True)
 with (archive/'storage.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  journal=archive/'manifest.json'
  random=inputs('ip-random');official=inputs('libero')
  assert len(random)==50 and not set(random)&set(official)
  assert sha(ops/'ip-random.sha256')==read(ops/'deployment.json')['ip_random_manifest_sha256']
  manifest=read(journal) if journal.is_file() else {}
  random={k:h for k,h in random.items() if k.startswith('source/libero10_500_train/data/')}
  assert len(random)==45
  if mode=='prepare':
   assert not (archive/'offloaded.json').exists()
   local=read(ops/'inspection-dec14-2100/ip-local.json')
   with tempfile.TemporaryDirectory(prefix='rose-ip-pack-') as tmp:
    scratch=Path(tmp)
    for name,expected in sorted(random.items()):
     p=data/name;basis=basis_for(p)
     assert p.parent==source/'data/chunk-000' and p.stat().st_nlink==1 and p.resolve()==p
     assert sha(p)==expected==local[name]['sha256'] and p.stat().st_size==local[name]['bytes']
     basis_hash=official[str(basis.relative_to(data))];assert sha(basis)==basis_hash
     with tempfile.TemporaryDirectory(dir=tmp) as stage:
      work=Path(stage);dest=work/'shard';batch=work/'delta'
      shutil.copyfile(basis,dest)
      subprocess.run(['rsync','-I','--block-size=1024','--no-whole-file','--only-write-batch='+str(batch),str(p),str(dest)],check=True)
      packed=work/'patch.zst';subprocess.run(['zstd','-q','-2',str(batch),'-o',str(packed)],check=True)
      patch=archive/(p.name+'.rsync.zst');shutil.copyfile(packed,patch.with_suffix('.tmp'));os.replace(patch.with_suffix('.tmp'),patch)
      row=dict(bytes=p.stat().st_size,sha256=expected,basis_sha256=basis_hash,delta=patch.name,delta_bytes=patch.stat().st_size,delta_sha256=sha(patch))
      reconstruct(p,row,dest,work);manifest[name]=row
   assert set(manifest)==set(random)
   save(journal,manifest)
   print(sum(x['bytes']-x['delta_bytes'] for x in manifest.values()),flush=True)
   return
  assert set(manifest)==set(random)
  if mode=='release':
   gate=read(ops/'inspection-dec14-2100/ip-barrier.json')
   rows=command('squeue','-rh','-j','4240042','-o','%i|%j|%T|%E').split('|')
   assert rows[:3]==['4240042','rose-paper-ip_random','PENDING'] and str(gate['restore'])+'(unfulfilled)' in rows[3]
   assert command('squeue','-rh','-j',str(gate['restore']),'-o','%T')=='PENDING'
   local=read(ops/'inspection-dec14-2100/ip-local.json')
   for n,row in manifest.items():
    p=data/n
    assert sha(archive/row['delta'])==row['delta_sha256'] and sha(basis_for(p))==row['basis_sha256']
    assert row['sha256']==local[n]['sha256']==random[n] and row['bytes']==local[n]['bytes']
    if p.is_file():assert p.stat().st_nlink==1 and sha(p)==row['sha256']
    else:assert (archive/'offloaded.json').exists()
   # Commit the recovery record before removing any verified source bytes.
   save(archive/'offloaded.json',dict(manifest=sha(journal),local='data/libero_paper_20261104',restore=gate['restore'],net_bytes=sum(x['bytes']-x['delta_bytes'] for x in manifest.values())))
   for n in manifest:(data/n).unlink(missing_ok=True)
   return
  assert mode=='restore'
  with tempfile.TemporaryDirectory(prefix='rose-ip-restore-') as tmp:
   for n,row in manifest.items():
    p=data/n
    if p.exists():
     assert sha(p)==random[n];continue
    scratch=Path(tmp);dest=scratch/'shard';reconstruct(p,row,dest,scratch)
    staging=p.with_suffix('.restore-tmp')
    shutil.copyfile(dest,staging)
    assert sha(staging)==random[n]
    os.replace(staging,p)
  subprocess.run(['sha256sum','--quiet','-c',str(ops/'ip-random.sha256')],cwd=data,check=True)
  save(archive/'restored.json',dict(manifest=sha(journal),files=len(manifest),job=os.environ['SLURM_JOB_ID']))
if __name__=='__main__':main(sys.argv[1])
