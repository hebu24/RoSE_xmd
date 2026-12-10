"""Isolated reproduction; never edit the frozen RoSE evaluator modules."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
ROOT = SCRIPTS.parents[1]
BASE = ROOT / 'outputs/hamster_colosseum/flowmatch'
UPSTREAM = ROOT / 'third_party/3d_flowmatch_actor'
sys.path.append(str(SCRIPTS))
sys.path.insert(0, str(UPSTREAM))

