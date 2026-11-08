"""Validate all three final checkpoints' evaluations and produce a combined table."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/rebuttal_progress_training_20261108'
BASE = ROOT / 'outputs/rebuttal_progress_20261108'
TASKS = ['PickCube-v1', 'LiftPegUpright-v1', 'PokeCube-v1']
CONDITIONS = ['clean'] + [f'{mode}:{sigma}' for mode in ['reference', 'stpm']
                          for sigma in ['.02', '.05', '.1', '.2']] + ['astra']


def main():
    baseline = json.loads((BASE / 'summary.json').read_text())['results']
    comparisons = {}
    for task in TASKS:
        train = OUT / 'train' / task
        status = json.loads((train / 'status.json').read_text())
        config = json.loads((train / 'config.json').read_text())
        assert status['state'] == 'COMPLETE' and status['steps'] == 10000
        assert list(status['stage_sample_counts'].values()) == [256000] * 5
        assert [x['sigma'] for x in config['curriculum']] == [0, .02, .05, .1, .2]
        assert config['train_sources'] == 500 and config['stpm_frozen']
        rows = []
        for condition in CONDITIONS:
            filename = condition.replace(':', '_') + '.json'
            old = baseline[task][condition]
            new = json.loads((OUT / 'eval' / task / filename).read_text())
            assert new['task'] == task and new['condition'] == condition
            assert new['episodes'] == 50 and len(new['per_episode']) == 50
            assert new['iteration'] == config['initial_iteration'] + 10000
            assert new['checkpoint'].endswith(f'/train/{task}/final.pt')
            assert new['success_count'] == sum(x['success'] for x in new['per_episode'])
            assert new['success_rate'] == new['success_count'] / 50
            assert [(x['source_id'], x['reset_seed']) for x in old['per_episode']] == [
                (x['source_id'], x['reset_seed']) for x in new['per_episode']]
            if condition.startswith('reference:') or condition == 'astra':
                noise_file = condition.replace(':', '_') + '_noise.json'
                matches = list((BASE / task).rglob(noise_file))
                assert len(matches) == 1
                before = json.loads(matches[0].read_text())
                after = json.loads((OUT / 'eval' / task / noise_file).read_text())
                assert before['reference'] == after['reference']
            rows.append(dict(condition=condition, before=old['success_count'], after=new['success_count'],
                             difference_pp=2 * (new['success_count'] - old['success_count'])))
        comparisons[task] = rows
    (OUT / 'comparison_all.json').write_text(json.dumps(dict(episodes_per_condition=50,
        new_rollouts=1500, tasks=comparisons), indent=2))
    lines = ['| 方案 | 高斯噪声标准差 σ | PickCube | LiftPegUpright | PokeCube | PokeCube（噪声微调后） | PickCube（噪声微调后） | LiftPegUpright（噪声微调后） |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for i, condition in enumerate(CONDITIONS):
        mode, _, strength = condition.partition(':')
        label = {'clean': '无额外噪声（两组共享基线）', 'reference': '参考progress标注加噪',
                 'stpm': 'STPM预测progress加噪', 'astra': 'Astra生成3D keypoint＋progress'}[mode]
        sigma = f'{float(strength):.2f}' if strength else ('0' if mode == 'clean' else '—')
        counts = [comparisons[t][i]['before'] for t in TASKS]
        counts += [comparisons[t][i]['after'] for t in [TASKS[2], TASKS[0], TASKS[1]]]
        lines.append('| ' + ' | '.join([label, sigma] + [f'{n*2}%（{n}/50）' for n in counts]) + ' |')
    (OUT / 'combined_table.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
