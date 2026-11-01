"""Report only observed metrics; distinguish incomplete training from reproduction."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
for f in sorted(a.root.rglob('eval_metrics.jsonl')):
    rows={x['iteration']:x for line in f.read_text().splitlines() if (x:=json.loads(line))}
    values=list(rows.values()); ranked=sorted(values,key=lambda x:x['success_once'],reverse=True)
    print(json.dumps({'run':str(f.parent),'evaluations':len(values),
        'latest':max(values,key=lambda x:x['iteration']) if values else None,
        'top3_success_percent':sum(x['success_once'] for x in ranked[:3])/3*100 if len(values)>=3 else None,
        'top3_checkpoints':[x['iteration'] for x in ranked[:3]] if len(values)>=3 else [],
        'training_complete':max(rows,default=0)>=300000},ensure_ascii=False))
