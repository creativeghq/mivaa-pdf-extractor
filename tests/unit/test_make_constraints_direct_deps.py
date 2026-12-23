"""A declared package's direct deps are released with it, or a floor raise can never resolve."""
import importlib.util
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "scripts/deploy/make_constraints.py"
spec = importlib.util.spec_from_file_location("make_constraints_under_test", _SRC)
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def test_direct_deps_of_a_declared_package_are_released():
    requires = {"pydantic": ["annotated-types>=0.6.0", "pydantic-core==2.46.4", "typing_extensions>=4.14.1"]}
    got = mc.direct_dependency_names({"pydantic"}, lambda n: requires.get(n, []))
    assert got == {"annotated-types", "pydantic-core", "typing-extensions"}


def test_deps_of_undeclared_packages_stay_constrained():
    requires = {"pydantic": ["pydantic-core==2"], "other": ["numpy>=1"]}
    assert "numpy" not in mc.direct_dependency_names({"pydantic"}, lambda n: requires.get(n, []))


def test_the_deploy_stops_when_the_reconcile_fails():
    wf = (Path(__file__).resolve().parents[2] / ".github/workflows/deploy.yml").read_text(encoding="utf-8")
    line = next(l for l in wf.splitlines() if "pip install -r requirements.txt -c /tmp/venv_constraints.txt" in l)
    assert "|| {" in line and "exit 1" in line
