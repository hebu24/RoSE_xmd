"""Audit every lambda=0 action chunk against the native IP, outside formal results."""
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
queue=ROOT/'outputs/rebuttal_lambda_20261108/queue_gpu1.json'
while json.loads(queue.read_text()).get('state')!='COMPLETE':
    if json.loads(queue.read_text()).get('state')=='FAILED':
        raise RuntimeError('Main queue failed')
    time.sleep(10)

import run_eval
from sampler import LambdaSampler


class EveryChunkAudit(LambdaSampler):
    def __call__(self,*args,**kwargs):
        self.audit['calls']=0
        result=super().__call__(*args,**kwargs)
        self.audit['audited_chunks']=self.audit.get('audited_chunks',0)+1
        self.audit['all_chunks_max_abs_error']=max(self.audit.get('all_chunks_max_abs_error',0),
                                                  self.audit['endpoint_max_abs_error'])
        return result


if __name__=='__main__':
    run_eval.LambdaSampler=EveryChunkAudit
    sys.argv=[sys.argv[0],'--task','PokeCube-v1','--output',str(ROOT/'outputs/rebuttal_lambda_20261108/native_audit_poke'),
              '--envs','25','--episodes','50','--conditions','reference:.1','--lambdas','0']
    run_eval.main()
