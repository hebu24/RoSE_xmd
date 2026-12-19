"""Admit each IP phase from its real inputs and concurrent shared-storage requirements."""
import fcntl,json,os,shutil,subprocess,sys
from pathlib import Path
import ip_storage as storage
o=storage.out; v=storage.visit; ops=storage.ops
read=storage.read; save=storage.save; query=storage.command
MODEL=289757719*4+8*1024**2
FULL=3*MODEL+8*1024**2
PEAK={'ip_random':13*MODEL+2*FULL,'ip_refmix':14*MODEL+2*FULL}
def reserves():
 costs={}
 for m,slots in [('dp',13),('dit',13),('stc',7)]:
  if (o/(m+'.done')).exists():continue
  d=o/m/'checkpoints'
  c=(d/'last').resolve(strict=True)
  model=(c/'pretrained_model/model.safetensors').stat().st_size
  full=sum(p.stat().st_size for p in c.rglob('*') if p.is_file())
  credited=sum(1 for p in d.glob('[0-9]*/pretrained_model/model.safetensors')
               if p.parents[1]!=c and not (p.parents[1]/'training_state').exists() and p.stat().st_nlink==1)
  costs[m]=full+max(0,slots-credited)*model+64*1024**2
 for t in ('LiftPegUpright-v1','PokeCube-v1','PickCube-v1'):
  for m,peak,floor in [('dit',4_700_000_000,1_100_000_000),('stc',4_700_000_000,1_300_000_000)]:
   w=o/'joint'/t
   if (w/(m+'.done')).is_file():continue
   used=sum(p.stat().st_size for p in (w/'runs'/m/'checkpoints').glob('*.pt') if p.stat().st_nlink==1)
   costs[t+'/'+m]=max(floor,peak-used)
 costs['margin']=1_000_000_000
 if not (o/'inspection-20261214T0300/corrected-dp15/verified.json').exists():costs['pilot']=3_500_000_000
 # Independently stored first-interval repair trials also rotate a full checkpoint.
 repair_path=str(ops/'inspection-dec16-0600')
 if repair_path not in sys.path:sys.path.insert(0,repair_path)
 from repair_storage import admitted
 costs.update(admitted())
 return costs
def main(m):
 ids={'ip_random':'4240042','ip_refmix':'4240043'}
 job=os.environ['SLURM_JOB_ID'];client=ids[m]
 ledger=v/(m+'-gate.json')
 guard=(ops/'parallel-dec14/dispatch.lock').open('a')
 fcntl.flock(guard,fcntl.LOCK_EX)
 line=query('squeue','-rh','-j',client,'-o','%j|%T|%E')
 assert line.startswith('rose-paper-'+m+'|PENDING|') and job+'(unfulfilled)' in line
 assert all((o/f'stpm_task{i}.done').is_file() for i in range(10))
 if m=='ip_refmix':
  assert read(o/'ip_random.done')['step']==90000 and read(o/'ip_random/checkpoints/last/training_state/training_step.json')['step']==90000
 manifest=read(storage.archive/'manifest.json')
 missing=sum(row['bytes'] for n,row in manifest.items() if not (storage.data/n).exists()) if m=='ip_random' else 0
 costs=reserves();free=shutil.disk_usage(o).free
 decision=dict(job=job,client=client,method=m,free=free,writers=costs,phase_peak=PEAK[m],restore_bytes=missing)
 balance=free-sum(costs.values())-PEAK[m]-missing
 decision['remaining']=balance
 if balance<0:
  new=query('sbatch','--parsable','--no-requeue','-p','dheld,all','-x','grogu-3-30,grogu-3-20','-c2','--mem=2G','-t','00:45:00',
   '--begin=now+3hours','--dependency=afterany:'+job,'-J','rose-paper-'+m+'-capacity','-o',str(o/'logs'/('21-'+m+'-gate-%j.log')),
   '--chdir='+str(ops.parent),'--wrap='+sys.executable+' '+str(Path(__file__).resolve())+' '+m).split(';')[0]
  subprocess.run(['scontrol','update','JobId='+client,'Dependency=afterok:'+new],check=True)
  save(ledger,dict(decision,status='waiting for capacity',next=new));return
 if m=='ip_random':storage.main('restore')
 save(ledger,dict(decision,status='admitted',reserved=PEAK[m]))
if __name__=='__main__':main(sys.argv[1])
