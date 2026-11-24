"""CLAUDE.md rules 1 and 10, enforced by reading the source code.

* Detection, feature and tracking code never imports the simulator (or the
  demo scene, the simulator adapter, or the evaluation package).
* Outside magnull/eval and magnull/sources, nothing calls the simulator's
  ground-truth accessors (truth_bursts / truth_params / truth_tracks).
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "magnull"
FORBIDDEN_IMPORTS = ("magnull.sources.simulator", "magnull.sources.simulated",
                     "magnull.sources.demo", "magnull.eval")
TRUTH_ACCESSORS = {"truth_bursts", "truth_params", "truth_tracks"}


def imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names |= {f"{node.module}.{a.name}" for a in node.names}
    return names


PIPELINE_FILES = sorted(p for pkg in ("dsp", "tracking") for p in (ROOT / pkg).glob("*.py"))


@pytest.mark.parametrize("path", PIPELINE_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_pipeline_code_never_imports_the_simulator(path):
    bad = {n for n in imports_of(path) if n.startswith(FORBIDDEN_IMPORTS)}
    assert not bad, f"{path.name} imports {bad}"


def test_the_check_covers_detection_features_and_tracking():
    names = {p.name for p in PIPELINE_FILES}
    assert {"detect.py", "features.py", "blocks.py", "contacts.py", "profile.py"} <= names


def test_only_eval_and_sources_touch_ground_truth_accessors():
    offenders = []
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT).parts
        if rel[0] in ("eval", "sources"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in TRUTH_ACCESSORS:
                offenders.append(f"{'/'.join(rel)}:{node.lineno} .{node.attr}")
    assert not offenders, offenders


def test_simulator_source_returns_iq_only():
    from magnull.sources.simulated import SimulatorSource
    out = SimulatorSource(seed=0).read(20_000)
    assert type(out).__name__ == "ndarray"                 # not a (iq, truth) tuple
