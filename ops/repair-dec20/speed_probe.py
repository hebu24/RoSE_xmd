import os,sys,json,time,math
from pathlib import Path
import torch
from lerobot.scripts import lerobot_train_recovery as trainer
from lerobot.utils.import_utils import register_third_party_plugins
work=Path(os.environ['TMPDIR'])
method=sys.argv[1]
cfg=json.loads((Path('/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20')/(method+'.json')).read_text())
cfg.update(output_dir=str(work/'run'),eval_freq=0,save_checkpoint=False,log_freq=1,num_workers=2)
cfg['dataset']['root']='/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20/data-dp'
spec=work/'config.json'
spec.write_text(json.dumps(cfg))
sys.argv=[sys.argv[0],'--config_path='+str(spec)]
sizes=[1,4,8,16,32,64,128]
os.environ['ROSE_STOP_AT_STEP']=str(len(sizes)*3)
native=trainer.update_policy
iteration=0
def timed(*args,**kwargs):
 global iteration
 micro=sizes[iteration//3]
 os.environ['ROSE_MICROBATCH']=str(micro)
 torch.cuda.synchronize()
 torch.cuda.reset_peak_memory_stats()
 start=time.perf_counter()
 try: result=native(*args,**kwargs)
 except torch.OutOfMemoryError:
  print('BENCH_OOM',method,micro,flush=True)
  raise SystemExit(0)
 torch.cuda.synchronize()
 print('BENCH_RESULT',method,micro,iteration%3,round(time.perf_counter()-start,3),round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
 iteration+=1
 return result
trainer.update_policy=timed
register_third_party_plugins()
trainer.main()
