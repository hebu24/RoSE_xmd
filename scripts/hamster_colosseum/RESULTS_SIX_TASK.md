# Completed fixed six-task nominal comparison

All six tasks finished training and formal evaluation by 2026-11-12 14:59:22 (Asia/Shanghai). This completes the initial six-task subset, not the requested original eleven-task comparison or a perturbation benchmark.

| Task | Reconstructed 3DFA, 500k | RoSE specific, 50k | Difference |
|---|---:|---:|---:|
| close_box | 25/50 (50%) | 46/50 (92%) | +42 pp |
| open_drawer | 49/50 (98%) | 38/50 (76%) | -22 pp |
| close_laptop_lid | 50/50 (100%) | 50/50 (100%) | 0 pp |
| slide_block_to_target | 50/50 (100%) | 50/50 (100%) | 0 pp |
| basketball_in_hoop | 2/50 (4%) | 42/50 (84%) | +80 pp |
| reach_and_drag | 8/50 (16%) | 32/50 (64%) | +48 pp |
| Equal-task mean | 184/300 (61.33%) | 258/300 (86.00%) | +24.67 pp |

The fixed-task paired bootstrap 95% interval for the downstream difference is **[20.00,29.00] percentage points**. RoSE wins 89 paired episodes, loses 15 and ties 196. This supports an aggregate improvement over this independent reconstruction on these six nominal tasks. It does not establish superiority to author-released downstream code, the paper's eleven-task mean, or high-success SOTA across tasks. The baseline is strong on drawer/laptop/slide but weak on basket/drag; RoSE is worse on drawer.

## Path ablations and training budgets

RoSE without a path achieves **85.67% (257/300)**, versus 86.00% guided. The paired difference is +0.33 pp, 95% interval **[-2.33,3.00]**: these tests do not demonstrate a RoSE path-conditioning benefit. Reconstructed 3DFA without a path achieves 28.00%; its guided-minus-blank difference is +33.33 pp [29.00,37.67]. Blank inputs also remove reference progress.

The separately predeclared 50k 3DFA checkpoint achieves47.67%;500k improves it by13.67 pp [10.00,17.33]. RoSE random-stage25k achieves81.00%;specific-stage50k achieves86.00%. That stage difference changes training duration as well as masking, so it does not isolate mask-specific training. No checkpoint was selected using test outcomes.

## Protocol and evidence

Each task uses the same100successful training demonstrations for both downstreams, the same genuine frozen3D HAMSTER cached plans,20validation seeds10000–10019 and50test seeds20000–20049, variation0,250action limit and4executed actions per query. No oracle test demonstrations are inputs. Downstream architectures/observations differ as documented in flowmatch/README.md; RoSE's backbone remains unchanged across tasks/stages. Six-task results include four models, each with guided/blank tests:2400formal and480validation outcomes, all complete. Bootstrap uses20,000 matched within-task draws, seed1800; uncertainty is conditional on fixed tasks/checkpoints, with no training-seed, task-population or multiplicity adjustment.

Drawer500k guided seed20003 had one pre-action cached-scene initialization exhaustion. The already configured bounded scheduler retried the same seed/cache/checkpoint and completed it; the error and reset history remain recorded. No failed policy outcome was retried or excluded. Six older infrastructure exceptions also remain in prior runs. Baseline action errors remain policy failures.

The full-coverage analysis initially exposed a schema mismatch: paired RoSE stores task-level FINAL checkpoint/evaluator freezes but does not write per-variant PROTOCOL runtime-source manifests. Analysis v3 verifies those actual freezes, frozen validation summaries, all records/seeds/counts/weights and the preserved1836-file formal-test manifest;3DFA additionally has verified PROTOCOL source/runtime hashes. It explicitly discloses the missing historical RoSE runtime manifests instead of manufacturing them. No experiment source, checkpoint, result or protocol was modified. The complete report preserves3012sourceJSON hashes, all rechecked after generation.

- [Full eight-variant table, confidence intervals and provenance](../../artifacts/hamster_colosseum/hourly_20261112_1500/six_task_500k_1500.md)
- [Machine-readable results and source hashes](../../artifacts/hamster_colosseum/hourly_20261112_1500/six_task_500k_1500.json)
- [Drawer paired comparisons](../../artifacts/hamster_colosseum/hourly_20261112_1500/drawer500k_comparison_1500.md)
- [Summary schema correction](../../artifacts/hamster_colosseum/hourly_20261112_1500/analysis_compatibility.md)

## Remaining scope

The original eleven-task roster and matching nominal settings remain unverified. The official repository README was refreshed on2026-11-12 and still provides planner inference only; issue3 still has no comments. The user sends author correspondence and has been asked whether the roster/settings were supplied. Do not invent five additional tasks or assume all current six belong to the original eleven. Matching robustness perturbations/aggregation remain separate outstanding scope. COMPLETE.json was not written, hourly maintenance remains enabled, and InstructVLA has not started. All three allocated GPUs have finished their assigned six-task work; no duplicate training was launched.

## Concise English comment supported by these results

On six Colosseum tasks using the same demonstrations and a common 3D HAMSTER planner, replacing an independently reconstructed 3DFA downstream with RoSE increases mean nominal success from61.3% to86.0% (+24.7 percentage points; paired95% CI20.0–29.0). Gains are task-dependent: RoSE underperforms on opening the drawer. We report this as a controlled downstream comparison, not a reproduction of the paper's eleven-task result; the current path ablation does not establish a path-conditioning benefit.
