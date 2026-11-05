"""Rebuild this completed run's metrics and curves from archived evidence."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (p / 'eval_metrics.jsonl').read_text().splitlines() if line.strip()]
assert [r['iteration'] for r in rows] == list(range(5000, 100001, 5000))
assert json.loads((p / 'fig4_dit100.done').read_text())['returncode'] == 0
audit = json.loads((p / 'checkpoint_audit.json').read_text())
latest = next(c for c in audit if c['path'].endswith('/latest.pt'))
assert latest['iteration'] == 100000
assert {'optimizer', 'scheduler', 'ema'} <= set(latest['keys'])
manifest = json.loads((p / 'data_manifest.json').read_text())
for key in ['source_ids', 'seeds']:
    train, test = map(set, [manifest[key]['train'], manifest[key]['eval']])
    assert len(train) == 100 and len(test) == 80 and not train & test
top = sorted(rows, key=lambda r: r['success_once'], reverse=True)[:3]
result = {
    'status': 'training_complete_figure4_comparison_pending',
    'completed_updates': 100000, 'evaluations': len(rows),
    'top3_sr': sum(r['success_once'] for r in top) / 3,
    'top3_iterations': [r['iteration'] for r in top],
    'final_sr': rows[-1]['success_once'], 'final_sr_at_end': rows[-1]['success_at_end'],
    'paper_figure4_dit_bar': 0.572,
    'paper_comparison': 'Figure4(b) shows one DiT bar (57.2%) without per-task values. Do not treat it as a Poke-only target. Await all three tasks and verify aggregation/Top3 scope.',
    'ce': 'Unconditioned DiT; no reference CE recorded or accepted.',
    'protocol': '100 demonstrations,80 held-out episodes,100k updates,batch64,lr1e-4,seed1,no mask,no RePaint. New solver data and single-GPU implementation differences retained.'
}
(p / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
with (p / 'metrics.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
fig, ax = plt.subplots(figsize=(8, 4.5))
for key, label in [('success_once', 'SR once'), ('success_at_end', 'SR at end')]:
    ax.plot([r['iteration'] / 1000 for r in rows], [r[key] * 100 for r in rows], marker='.', label=label)
ax.axhline(result['top3_sr'] * 100, color='gray', linestyle=':', label='Full-run Top-3 SR: 68.33%')
ax.set(xlabel='Optimizer updates (thousands)', ylabel='Success rate (%)', ylim=(0, 100), title='PokeCube Figure4 DiT: 100 demos / 80 eval episodes / seed 1')
ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
fig.savefig(p / 'curves.png', dpi=160); fig.savefig(p / 'curves.pdf'); plt.close(fig)
print(json.dumps(result, indent=2))
