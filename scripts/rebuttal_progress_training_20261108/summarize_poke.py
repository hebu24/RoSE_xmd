"""Compare the final curriculum checkpoint against the frozen PokeCube baseline."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/rebuttal_progress_training_20261108'
CONDITIONS = ['clean'] + [f'{mode}:{sigma}' for mode in ['reference', 'stpm']
                          for sigma in ['.02', '.05', '.1', '.2']] + ['astra']


def main():
    training = json.loads((OUT / 'train/PokeCube-v1/status.json').read_text())
    assert training['state'] == 'COMPLETE' and training['steps'] == 10000
    rows = []
    for condition in CONDITIONS:
        filename = condition.replace(':', '_') + '.json'
        old = json.loads((ROOT / 'outputs/rebuttal_progress_20261108/PokeCube-v1' / filename).read_text())
        new = json.loads((OUT / 'eval/PokeCube-v1' / filename).read_text())
        assert new['episodes'] == 50 and len(new['per_episode']) == 50
        assert new['iteration'] == 310000 and new['checkpoint'].endswith('/final.pt')
        assert new['success_count'] == sum(x['success'] for x in new['per_episode'])
        assert new['success_rate'] == new['success_count'] / 50
        assert [(x['source_id'], x['reset_seed']) for x in old['per_episode']] == [
            (x['source_id'], x['reset_seed']) for x in new['per_episode']]
        if condition.startswith('reference:') or condition == 'astra':
            noise_file = condition.replace(':', '_') + '_noise.json'
            before = json.loads((ROOT / 'outputs/rebuttal_progress_20261108/PokeCube-v1' / noise_file).read_text())
            after = json.loads((OUT / 'eval/PokeCube-v1' / noise_file).read_text())
            assert before['reference'] == after['reference']
        rows.append(dict(condition=condition, before=old['success_count'], after=new['success_count'],
                         difference_pp=2 * (new['success_count'] - old['success_count'])))
    (OUT / 'comparison.json').write_text(json.dumps(dict(episodes_per_condition=50, rows=rows), indent=2))
    lines = ['PokeCube参考progress噪声分阶段微调：从原300k EMA权重继续训练10,000步，σ=0→0.02→0.05→0.10→0.20，每阶段2,000步；batch=128，初始学习率1e-5（含warmup与cosine衰减），保留原四类训练mask，STPM冻结。仅评测最终310k EMA checkpoint；与原评测使用相同50个初态、随机种子及稀疏 `3D_points@0.2`，Astra参考固定。', '',
             '| 评测条件 | σ | 原checkpoint | 噪声微调后 | 变化（百分点） |',
             '|---|---:|---:|---:|---:|']
    for row in rows:
        mode, _, strength = row['condition'].partition(':')
        label = {'clean': '无额外噪声', 'reference': '参考progress标注加噪',
                 'stpm': 'STPM预测progress加噪', 'astra': 'Astra参考'}[mode]
        sigma = f'{float(strength):.2f}' if strength else ('0' if mode == 'clean' else '—')
        lines.append(f"| {label} | {sigma} | {row['before']*2}%（{row['before']}/50） | "
                     f"{row['after']*2}%（{row['after']}/50） | {row['difference_pp']:+d} |")
    lines += ['', '新增500回合；[微调前后对比记录](../outputs/rebuttal_progress_training_20261108/comparison.json)。']
    (OUT / 'result_table.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
