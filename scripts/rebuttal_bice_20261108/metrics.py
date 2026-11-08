"""BiCE exactly as defined in docs/Rebuttal.md, using shared normalized actions."""
import numpy as np


def score(actions, progress, reference, mask):
    actions = np.asarray(actions, dtype=np.float64)
    progress = np.asarray(progress, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    mask = np.asarray(mask)
    if actions.ndim != 2 or len(actions) == 0 or progress.shape != (len(actions),):
        raise ValueError('Expected nonempty (T,D) actions and one progress per action')
    if not np.isfinite(actions).all() or not np.isfinite(progress).all():
        raise ValueError('Nonfinite rollout')
    if np.any((progress < 0) | (progress > 1)):
        raise ValueError('Progress outside [0,1]')
    points = []
    for row in range(len(reference)):
        dims = np.flatnonzero(mask[row, :actions.shape[1]] > .5)
        if not len(dims):
            continue
        delta = actions[:, dims] - reference[row, dims]
        distances = np.sqrt(np.mean((delta / 2.) ** 2, axis=1))
        space_idx = int(np.argmin(distances))
        target_p = reference[row, -1]
        progress_idx = int(np.argmin(np.abs(progress - target_p)))
        ep = float(abs(progress[space_idx] - target_p))
        es = float(distances[progress_idx])
        l2 = float(np.linalg.norm(delta[space_idx]))
        points.append(dict(row=row, dims=dims.tolist(), target_progress=float(target_p),
                           spatial_match_step=space_idx, progress_match_step=progress_idx,
                           progress_error=ep, spatial_error=es, bice=ep+es,
                           ce_l2=l2, ce_legacy=l2/len(dims)))
    if not points:
        raise ValueError('No visible constraints')
    result = {k:float(np.mean([p[k] for p in points])) for k in
              ('progress_error','spatial_error','bice','ce_l2','ce_legacy')}
    result.update(num_constraints=len(points), points=points)
    return result


def summarize(episodes):
    rng = np.random.default_rng(20261108)
    source_ids = sorted(set(r.get('source_id',i) for i,r in enumerate(episodes)))
    indices = rng.integers(0, len(source_ids), (2000, len(source_ids)))
    result = dict(episodes=len(episodes), success_count=sum(r['success_once'] for r in episodes))
    result['bootstrap_unit'] = 'source_id (all mask copies resampled together)'
    for key in ('success_once','success_at_end','bice','progress_error','spatial_error','ce_l2','ce_legacy'):
        values = np.asarray([r[key] for r in episodes], dtype=float)
        result[key] = float(values.mean())
        grouped = np.asarray([np.mean([r[key] for i,r in enumerate(episodes) if r.get('source_id',i)==source])
                              for source in source_ids])
        result[key+'_ci95'] = np.quantile(grouped[indices].mean(axis=1), [.025,.975]).tolist()
    return result
