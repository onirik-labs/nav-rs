"""The `.pyi` stub names exactly what the module exports, and parses."""

import ast
import pathlib

import nav_rs

PKG = pathlib.Path(__file__).resolve().parents[1] / "python" / "nav_rs"


def stub_names(path):
    tree = ast.parse(path.read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def public(names):
    return {n for n in names if not n.startswith("_")}


def test_the_stub_names_what_the_extension_exports():
    runtime = public(dir(nav_rs._nav_rs))
    assert public(stub_names(PKG / "_nav_rs.pyi")) == runtime


def test_the_package_reexports_all_of_it():
    assert set(nav_rs.__all__) == public(dir(nav_rs._nav_rs)) - {"__version__"}
    assert public(stub_names(PKG / "__init__.pyi")) <= set(nav_rs.__all__) | {"__all__"}


def test_every_method_the_stub_lists_exists():
    tree = ast.parse((PKG / "_nav_rs.pyi").read_text())
    # The exceptions' attributes live on the instances raised, not on the class.
    exceptions = {"PlanError", "GoalRefusal"}
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name not in exceptions):
        runtime = getattr(nav_rs, cls.name)
        for node in cls.body:
            name = getattr(node, "name", None) or getattr(getattr(node, "target", None), "id", None)
            if name and not name.startswith("__"):
                assert hasattr(runtime, name), f"{cls.name}.{name} is in the stub, not in the module"


def test_the_package_is_typed():
    assert (PKG / "py.typed").exists()
