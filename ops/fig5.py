"""Aggregate the three ManiSkill joint runs after all 60 paired evaluations."""
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean

out = Path("/grogu/user/buh/outputs/rose-paper-dec10")
tasks = ("LiftPegUpright-v1", "PickCube-v1", "PokeCube-v1")
steps = list(range(5000, 300001, 5000))
groups = {"3D points": ["3D_points#1"], "7D poses": ["pose_motion_planning#0"],
          "2D/3D flow": ["points#0", "3D_points#0"], "Mix0": ["mix0#0"]}

# Figure 5, page 8, printed labels. The combined flow bar represents two slots.
paper_sr_pct = {
    "stc": {"3D points":50.83, "7D poses":37.50, "2D/3D flow":80.00, "Mix0":69.17, "Average":63.50},
    "ip": {"3D points":82.50, "7D poses":86.66, "2D/3D flow":71.81, "Mix0":80.56, "Average":78.67},
    "repaint": {"3D points":75.56, "7D poses":83.44, "2D/3D flow":52.64, "Mix0":64.17, "Average":65.69},
}

def group_comparison(method, observed, overall):
    # Four displayed groups cover five equally frequent reference slots.
    weighted = mean(observed[g] for g, slots in groups.items() for _ in slots)
    assert math.isclose(weighted, overall, abs_tol=1e-6)
    values = {g:100*v for g,v in observed.items()}
    values["Average"] = 100*overall
    result = {"sr_pct":values}
    if method in paper_sr_pct:
        target = paper_sr_pct[method]
        paper_average = mean(target[g] for g, slots in groups.items() for _ in slots)
        assert abs(paper_average-target["Average"]) <= .01
        result["paper_sr_pct"] = target
        result["difference_pp"] = {g: values[g]-target[g] for g in target}
    return result

def observation(step, overall, ce, slots):
    assert math.isfinite(ce) and ce >= 0 and 0 <= overall <= 1
    expected_slots = [slot for names in groups.values() for slot in names]
    assert all(0 <= slots[s] <= 1 for s in expected_slots)
    assert math.isclose(mean(slots[s] for s in expected_slots), overall, abs_tol=1e-6)
    return dict(step=step, success_once=overall, ce_all_l2=ce, slots=slots,
                groups={g: mean(slots[s] for s in names) for g, names in groups.items()})

def collect(task):
    work = out/"joint"/task
    curves = {"ip": [], "stc": [], "plain": [], "repaint": []}
    for method in ("ip", "stc"):
        rows = [json.loads(line) for line in (work/"runs"/method/"eval_metrics.jsonl").read_text().splitlines()]
        assert [r["iteration"] for r in rows] == steps
        for r in rows:
            if method == "ip":
                slots = {slot: v["success_once"] for slot, v in r["by_mask_slot"].items()}
            else:
                slots = {s: r["success_once_"+s] for names in groups.values() for s in names}
            curves[method].append(observation(r["iteration"], r["success_once"], r["ce_all_l2"], slots))
    for step in steps:
        pair = work/"paired"/f"{step:06d}"
        receipt = json.loads((pair/"paired.json").read_text())
        assert receipt["step"] == step and len(receipt["weight_sha256"]) == 64
        for mode in ("plain", "repaint"):
            r = json.loads((pair/receipt["reports"][mode]/"metrics.json").read_text())
            assert r["mode"] == mode and r["episodes"] == 100 and r["ce_l2"]["num_total_valid_ce"] == 100
            slots = {s: v["success_once"] for s,v in r["by_mask_slot"].items()}
            curves[mode].append(observation(step, r["metrics"]["success_once"], r["ce_l2"]["ce_all"], slots))
    return curves

def main():
    curves = {task: collect(task) for task in tasks}
    summary = {}
    for method in ("ip","stc","plain","repaint"):
        top = {t: sorted(curves[t][method], key=lambda r: (-r["success_once"], r["step"]))[:3] for t in tasks}
        summary[method] = dict(
            top3_sr_steps={t: [r["step"] for r in top[t]] for t in tasks},
            sr_by_group={g: mean(mean(r["groups"][g] for r in top[t]) for t in tasks) for g in groups},
            mean_ce_l2_by_step={step: mean(curves[t][method][i]["ce_all_l2"] for t in tasks)
                                for i,step in enumerate(steps)})
        overall = mean(mean(r["success_once"] for r in top[t]) for t in tasks)
        summary[method].update(group_comparison(method, summary[method]["sr_by_group"], overall))
    report = dict(scope="ManiSkill only; equal task means. SR uses the three best overall SR checkpoints per task; published task/checkpoint pooling is unverified. The published Average matches weighting flow twice among four bars. CE uses every evaluated step.", curves=curves, summary=summary)
    file = out/"fig5.next"
    file.write_text(json.dumps(report, allow_nan=False, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (bars, lines) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    labels = {"stc":"STC", "ip":"IP", "repaint":"DiT + RePaint"}
    categories = [*groups, "Average"]
    for i, (method, label) in enumerate(labels.items()):
        entry = summary[method]
        bars.bar([j+(i-1)*0.25 for j in range(len(categories))],
                 [entry["sr_pct"][g] for g in categories], 0.24, label=label)
        if method in ("ip","repaint"):
            lines.plot([s/1000 for s in steps], list(entry["mean_ce_l2_by_step"].values()), label=label)
    bars.set_xticks(range(len(categories)), categories)
    bars.set(ylabel="Success rate (%)", ylim=(0,100), title="ManiSkill · three-task mean")
    lines.set(xlabel="Training updates (thousands)", ylabel="CE(all), nearest-point L2")
    bars.legend()
    lines.legend()
    image = out/"fig5.next.png"
    fig.savefig(image, dpi=180)
    plt.close(fig)
    image.replace(out/"fig5.png")
    file.replace(out/"fig5.json")

if __name__ == "__main__":
    env = Path("/grogu/user/buh/envs/rose-paper-dec10-ms/.venv")
    if Path(sys.prefix) != env:
        os.execv(str(env/"bin/python"), [str(env/"bin/python"), __file__])
    main()
