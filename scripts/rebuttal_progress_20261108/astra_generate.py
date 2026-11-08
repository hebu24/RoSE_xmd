#!/usr/bin/env python3
"""Generate frozen Astra geometry references from initial scenes only.

The gpt-6-astra agent authored these task rules before evaluation. This is one
agent-designed deterministic batch algorithm, not 150 independent model calls.
Only the supplied initial-scene JSON is read; no demonstration actions, successful
keypoints, learned-policy outputs, or rollout results are inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


VERSION = "astra_initial_geometry_v1"
RULES = {
    "PickCube-v1": {
        "progress": [0.0, 0.20, 0.36, 0.46, 0.64, 0.90, 1.0],
        "stages": ["initial_tcp", "above_cube", "cube_center", "grasp_dwell",
                   "lift_clear", "goal_center", "goal_dwell"],
        "approach_clearance_m": 0.08,
        "lift_clearance_m": 0.10,
        "minimum_lift_height_above_table_m": 0.12,
    },
    "LiftPegUpright-v1": {
        "progress": [0.0, 0.18, 0.32, 0.42, 0.70, 0.92, 1.0],
        "stages": ["initial_tcp", "above_peg", "peg_center", "grasp_dwell",
                   "lift_for_rotation", "upright_center", "upright_dwell"],
        "approach_clearance_m": 0.08,
        "rotation_clearance_m": 0.05,
    },
    "PokeCube-v1": {
        "progress": [0.0, 0.15, 0.27, 0.35, 0.48, 0.62, 0.72, 0.94, 1.0],
        "stages": ["initial_tcp", "above_peg", "peg_center", "grasp_dwell",
                   "lift_peg", "above_contact", "contact", "push_to_goal",
                   "goal_dwell"],
        "approach_clearance_m": 0.08,
        "transport_clearance_m": 0.06,
        "peg_axis": "cube_initial_local_x_projected_to_table_with_sign_toward_goal",
    },
}


def vec(value, n, label):
    if not isinstance(value, list) or len(value) != n:
        raise ValueError(f"{label}: expected a length-{n} list")
    result = [float(x) for x in value]
    if not all(math.isfinite(x) for x in result):
        raise ValueError(f"{label}: nonfinite value")
    return result


def rotation(q):
    w, x, y, z = q
    norm = math.sqrt(sum(a * a for a in q))
    if norm < 1e-8:
        raise ValueError("Invalid zero quaternion")
    w, x, y, z = (a / norm for a in q)
    return [[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
            [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
            [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]]


def world_to_base(point, base):
    rot = rotation(base[3:])
    delta = [point[j] - base[j] for j in range(3)]
    return [sum(rot[j][i] * delta[j] for j in range(3)) for i in range(3)]


def at_height(point, z):
    return [point[0], point[1], z]


def make_knots(scene):
    env = scene["env_id"]
    rules = RULES[env]
    tcp = vec(scene["tcp_pose"], 7, "tcp_pose")[:3]
    objects = scene["object_poses"]
    geometry = scene["geometry"]
    table = float(geometry["table_z"])
    if env == "PickCube-v1":
        cube = vec(objects["cube"], 7, "cube")[:3]
        goal = vec(scene["goal_pos"], 3, "goal_pos")
        above = at_height(cube, cube[2] + rules["approach_clearance_m"])
        lifted = at_height(cube, max(table + rules["minimum_lift_height_above_table_m"],
                                     cube[2] + rules["lift_clearance_m"], goal[2]))
        points = [tcp, above, cube, cube, lifted, goal, goal]
    elif env == "LiftPegUpright-v1":
        peg = vec(objects["peg"], 7, "peg")[:3]
        half_length = float(geometry["peg_half_length"])
        above = at_height(peg, peg[2] + rules["approach_clearance_m"])
        lifted = at_height(peg, table + half_length + rules["rotation_clearance_m"])
        upright = at_height(peg, table + half_length)
        points = [tcp, above, peg, peg, lifted, upright, upright]
    else:
        peg = vec(objects["peg"], 7, "peg")[:3]
        cube_pose = vec(objects["cube"], 7, "cube")
        cube, goal = cube_pose[:3], vec(scene["goal_pos"], 3, "goal_pos")
        cube_rot = rotation(cube_pose[3:])
        axis = [cube_rot[0][0], cube_rot[1][0]]
        axis_norm = math.hypot(*axis)
        if axis_norm < 1e-8:
            raise ValueError("PokeCube requires initially horizontal cube local x")
        axis = [a / axis_norm for a in axis]
        if sum(axis[j] * (goal[j] - cube[j]) for j in range(2)) < 0:
            axis = [-a for a in axis]
        reach = float(geometry["peg_half_length"]) + float(geometry["cube_half_size"])
        contact_z = table + float(geometry["peg_half_width"])
        transport_z = contact_z + rules["transport_clearance_m"]
        above = at_height(peg, peg[2] + rules["approach_clearance_m"])
        lifted = at_height(peg, transport_z)
        contact = [cube[j] - reach * axis[j] for j in range(2)] + [contact_z]
        above_contact = at_height(contact, transport_z)
        pushed = [contact[j] + goal[j] - cube[j] for j in range(2)] + [contact_z]
        points = [tcp, above, peg, peg, lifted, above_contact, contact, pushed, pushed]
    return [{"progress": p, "xyz_world": xyz, "stage": stage}
            for p, xyz, stage in zip(rules["progress"], points, rules["stages"])]


def interpolate(knots, progress):
    for a, b in zip(knots[:-1], knots[1:]):
        if progress <= b["progress"] + 1e-12:
            weight = (progress - a["progress"]) / (b["progress"] - a["progress"])
            return [(1-weight)*x + weight*y for x, y in zip(a["xyz_world"], b["xyz_world"])]
    return list(knots[-1]["xyz_world"])


def generate(scene):
    env = scene["env_id"]
    if env not in RULES:
        raise ValueError(f"Unsupported task {env}")
    length, budget = int(scene["traj_len"]), int(scene["keypoint_budget"])
    if length < 10 or budget != int(length * 0.2) or budget < 2:
        raise ValueError(f"Invalid 20% sparse budget: T={length}, K={budget}")
    base = vec(scene["robot_base_pose"], 7, "robot_base_pose")
    knots = make_knots(scene)
    # Uniform deterministic row sampling, including both endpoints. No test
    # trajectory, original sparse mask, or original selected row is inspected.
    rows = [int(math.floor(i * (length - 1) / (budget - 1) + 0.5)) for i in range(budget)]
    assert len(set(rows)) == budget
    points = []
    for row in rows:
        progress = row / (length - 1)
        xyz_world = interpolate(knots, progress)
        xyz = world_to_base(xyz_world, base)
        if not all(math.isfinite(x) and abs(x) <= 2 for x in xyz):
            raise ValueError(f"Nonfinite or controller-out-of-range point: {xyz}")
        points.append({"progress": progress, "xyz": xyz, "reference_row": row})
    return {"env_id": env, "source_id": scene["source_id"],
            "reset_seed": scene["reset_seed"], "traj_len": length,
            "keypoint_budget": budget, "coordinate_frame": "robot_controller_root",
            "units": "metres", "keypoints": points, "construction_knots_world": knots}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output, args.audit):
        if not path.name.startswith("astra_"):
            raise ValueError("Output filenames must begin with astra_")
        if path.exists():
            raise FileExistsError(f"Refusing to replace frozen artifact: {path}")
    raw = args.input.read_bytes()
    payload = json.loads(raw)
    scenes = payload["scenes"]
    identities = [(s["env_id"], str(s["source_id"])) for s in scenes]
    if len(set(identities)) != len(scenes):
        raise ValueError("Duplicate env_id/source_id")
    references = [generate(scene) for scene in scenes]
    provenance = {
        "algorithm_version": VERSION,
        "algorithm_author": "actual gpt-6-astra agent",
        "generation_method": "Astra-designed fixed geometric rules; deterministic batch computation",
        "observation_access": "privileged initial simulator geometry; not visual detection or RGB perception",
        "source_input_provenance": payload.get("provenance"),
        "independent_per_scene_model_calls": False,
        "scene_specific_model_calls": 0,
        "source_input_sha256": hashlib.sha256(raw).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "allowed_inputs": ["initial object/goal/robot geometry", "task/coordinate code",
                           "reference length and 20-percent keypoint count budgets"],
        "unused_inputs": ["RGB pixels (geometry-only variant)"],
        "excluded_inputs": ["test demonstration actions", "test demonstration keypoints",
                            "test rollout outcomes", "policy predictions"],
        "progress_method": "fixed task-phase fractions, sampled at row/(T-1)",
        "row_selection": "uniform endpoint-inclusive deterministic rounding",
        "xyz_normalization": "none: physical absolute controller-root XYZ in metres",
        "masked_dimensions": [0, 1, 2],
        "unconstrained_dimensions": "orientation and gripper are supplied by frozen policy",
        "assumptions": ["Panda TCP equals controller ee_link panda_hand_tcp",
                        "pd_ee_pose uses absolute unnormalized root-frame position",
                        "grasp TCP is approximated by object center",
                        "Lift orientation is left to frozen policy",
                        "Poke peg alignment follows initial cube local x; push displacement follows goal"],
        "rules_frozen_before_rollout": True,
        "fixed_rules": RULES,
    }
    output = {"schema_version": 1, "provenance": provenance, "references": references}
    counts = {env: sum(x["env_id"] == env for x in references) for env in RULES}
    encoded = (json.dumps(output, indent=2, allow_nan=False) + "\n").encode()
    audit = {"provenance": provenance, "input_path": str(args.input),
             "output_path": str(args.output), "output_sha256": hashlib.sha256(encoded).hexdigest(),
             "episodes_by_task": counts, "total_references": len(references),
             "total_keypoints": sum(x["keypoint_budget"] for x in references),
             "all_budgets_equal_floor_20_percent": True,
             "all_progress_strictly_increasing": True,
             "all_xyz_finite_and_in_controller_bounds": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)
    args.audit.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "audit": str(args.audit),
                      "episodes_by_task": counts, "total_keypoints": audit["total_keypoints"]}))


if __name__ == "__main__":
    main()
