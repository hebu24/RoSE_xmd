# Comparison with published 3D HAMSTER

User expanded the objective on 2026-11-09: train/evaluate the same eleven Colosseum tasks as 3D HAMSTER, then compare the nominal macro success rate against62.9%. Existing six-task results are preserved as the initial subset; completion of those six is no longer completion of the user objective. Do not write COMPLETE.json or disable the hourly timer on six-task coverage alone.

## Verified publication facts

Source: https://arxiv.org/html/2606.31329v1 (IV-A and Table III); official8-page PDF, project page, public repository and arXiv LaTeX source checked. Source text archived at artifacts/hamster_colosseum/paper_alignment/3d_hamster_main.tex.

- Eleven front-camera-visible Colosseum tasks,25 episodes per perturbation.
- Original downstream3DFA:100 demonstrations/task,500000 updates,batch64,actionchunk20.
- Original3DFA+3D HAMSTER: nominal62.9%; aggregate across reported perturbation conditions44.8%.
- Exact eleven task names, individual-task simulation scores and evaluation seeds/action limit are not specified in the inspected paper/source/public inference repository. GitHub issues1–3 do not supply the roster; issue3 has no replies at inspection.
- Original2025 2D HAMSTER Appendix F uses14 tasks and explicitly excludes basketball_in_hoop/open_drawer among six exclusions. It cannot establish the2026 eleven-task roster. Do not invent eleven names or assume the current six are all included.

## Execution plan

1. Continue all existing six-task queues; retain every frozen protocol and outcome.
2. Obtain evidence for the exact eleven-task roster and nominal evaluation settings. Store a versioned manifest with source provenance before launching missing tasks. Train the set difference, not an arbitrary five tasks.
3. Add a versioned expanded runtime rather than modifying environment.py or other frozen sources used by current runs. Replay each new task before100-demo collection and training. Retain collection failures. Use the existing backbone and random25000→specific25000 baseline protocol; disclose the50000 vs500000 training-budget difference. Any longer-training experiment must be separately declared and selected on validation only.
4. Evaluate all eleven with genuine frozen planner caches and all predeclared random/specific/blank variants. Reuse existing task results only if their evaluation settings are compatible; otherwise preserve them and perform an explicitly versioned full comparison evaluation. Report observation/controller/horizon/seed differences, rather than claim exact reproduction.
5. Report nominal eleven-task macro success and uncertainty against the paper62.9%. The current user expansion does not by itself turn nominal results into the paper's44.8% robustness aggregate. A full perturbation comparison additionally needs the matching perturbations and aggregation weights.

Latest user instruction: independently reproduce the 3DFA+HAMSTER downstream now, without waiting for correspondence. flowmatch/README.md defines a paired RGB-D reproduction on the existing six tasks, followed by expansion once the original roster is known. Do not invent additional task names. The user will send the two-question email themselves; the agent has NOT sent any external message.


## 2026-11-12 refresh after six-task completion

The six-task nominal reconstruction is complete; see RESULTS_SIX_TASK.md. Its61.33% baseline mean and86.00% RoSE mean cannot be compared directly to the paper's eleven-task62.9%. A fresh read-only GitHub check found the official README still inference-only (blob508616bc991ddc86a1903c14d3a98fc08e171d28) and issue3 still open with0comments. These inspected sources still do not establish the task roster. Evidence:artifacts/hamster_colosseum/hourly_20261112_1500/author_source_refresh.json. The user was asked whether author correspondence supplied task names/settings; no answer is assumed. Do not invent task names or silently redefine the eleven-task scope.


## 2026-11-13 00:01 source refresh

Read-only GitHub check: officialREADME blob remains508616bc991ddc86a1903c14d3a98fc08e171d28 (planner inference only);issue3 remains open with0comments and an empty comments response. These inspected sources still do not supply the original eleven-task roster/settings. Raw responses:artifacts/hamster_colosseum/hourly_20261113_0000/author_source_refresh.json. No external message was sent; no user author correspondence has been supplied.
