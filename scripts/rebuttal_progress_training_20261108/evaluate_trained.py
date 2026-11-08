"""Use exactly the previous evaluator, changing only the policy checkpoint."""
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/rebuttal_progress_20261108'))
import run_eval
original=run_eval.task_paths

def trained_paths(task):
    work,protocol,_=original(task)
    checkpoint=ROOT/'outputs/rebuttal_progress_training_20261108/train'/task/'final.pt'
    return work,protocol,checkpoint

if __name__=='__main__':
    run_eval.task_paths=trained_paths
    run_eval.main()
