"""T-06 step 1: the fast tier. Every test in slow_tests.txt carries @pytest.mark.slow and no other
test does, so `pytest -m "not slow"` runs exactly the tests that were measured as quick.
Reads the test files' source, so it imports nothing heavy."""
import ast
import pathlib

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent


def _listed():
    out = []
    for line in (HERE / "slow_tests.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            out.append(line)
    return out


def _marked_slow():
    found = set()
    for path in sorted(HERE.glob("test_*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                ast.unparse(d) == "pytest.mark.slow" for d in node.decorator_list
            ):
                found.add(f"tests/{path.name}::{node.name}")
    return found


def test_slow_marker_is_registered(request):
    assert any(m.split(":")[0].strip() == "slow" for m in request.config.getini("markers"))


def test_every_listed_slow_test_exists():
    missing = []
    for item in _listed():
        f, name = item.split("::")
        names = {n.name for n in ast.parse((ROOT / f).read_text()).body if isinstance(n, ast.FunctionDef)}
        if name not in names:
            missing.append(item)
    assert not missing, missing


def test_exactly_the_listed_tests_are_marked_slow():
    listed, marked = set(_listed()), _marked_slow()
    assert listed - marked == set(), sorted(listed - marked)
    assert marked - listed == set(), sorted(marked - listed)


def test_the_hour_long_viability_test_is_slow():
    assert "tests/test_viability.py::test_a_competent_band_persists_and_its_children_reproduce" in _listed()
