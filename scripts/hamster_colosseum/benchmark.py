"""Measure equal-effective-batch GPU update throughput before selecting microbatch."""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path
import torch
import numpy as np
from data import DemoDataset
from model import ColosseumIP


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(4);data=DemoDataset(a.data)
    sample=[data[i] for i in range(64)]
    batch={k:torch.as_tensor(np.stack([x[k] for x in sample])).cuda() for k in sample[0]}
    results=[]
    for micro in [16,32,64]:
        model=ColosseumIP().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
        times=[];torch.cuda.reset_peak_memory_stats()
        try:
            for step in range(12):
                torch.cuda.synchronize();start=time.perf_counter();optimizer.zero_grad(set_to_none=True)
                for i in range(0,64,micro):
                    with torch.autocast('cuda',dtype=torch.bfloat16):loss=model.loss(**{k:v[i:i+micro] for k,v in batch.items()})
                    (loss/(64//micro)).backward()
                optimizer.step();torch.cuda.synchronize()
                if step>=3:times.append(time.perf_counter()-start)
            results.append(dict(microbatch=micro,seconds_per_update=statistics.median(times),peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9))
        except torch.cuda.OutOfMemoryError:
            results.append(dict(microbatch=micro,error='OOM'))
        finally:
            del model,optimizer;gc.collect();torch.cuda.empty_cache()
    report=dict(gpu=torch.cuda.get_device_name(),effective_batch=64,results=results)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
