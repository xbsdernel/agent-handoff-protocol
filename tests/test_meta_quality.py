"""Meta-tests guarding test-suite quality (R-19).

Pure-AST checks over the test suite (excluding the two user-owned protected
files, which this workflow must not modify) plus synthetic-offender unit
tests proving each rule fires.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
# User-owned files with uncommitted cleanups in flight; excluded from scans
# (same exclusions as the CI lint gates, R-02). Remove when they land.
PROTECTED = {"test_run_context.py", "test_telemetry_models.py"}
SHIPPED_PACKAGES = ("ahp", "bench", "engine", "harness", "telemetry")
_ISSUE_REF = re.compile(r"(#\d+|R-\d+)")


def _test_files() -> list[Path]:
    return sorted(p for p in TESTS_DIR.glob("test_*.py") if p.name not in PROTECTED)


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _functions(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


# ---------------------------------------------------------------------------
# Checkers (pure functions over source text)
# ---------------------------------------------------------------------------


def find_vacuous_tests(source: str) -> list[str]:
    """Names of ``test_*`` functions whose body does nothing."""

    tree = ast.parse(source)
    offenders: list[str] = []
    for node in _functions(tree):
        if not node.name.startswith("test_"):
            continue
        body = [stmt for stmt in node.body if not _is_docstring(stmt)]

        def _is_noop(stmt: ast.stmt) -> bool:
            if isinstance(stmt, ast.Pass):
                return True
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                return stmt.value.value is Ellipsis
            if isinstance(stmt, ast.Return):
                return stmt.value is None or (
                    isinstance(stmt.value, ast.Constant) and stmt.value.value is None
                )
            return False

        if not body or all(_is_noop(stmt) for stmt in body):
            offenders.append(node.name)
    return offenders


def find_tests_without_assertions(source: str) -> list[str]:
    """Names of ``test_*`` functions with no assert and no ``pytest.raises``."""

    tree = ast.parse(source)
    offenders: list[str] = []
    for node in _functions(tree):
        if not node.name.startswith("test_"):
            continue
        has_assert = any(
            isinstance(n, ast.Assert)
            or (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id.lstrip("_").startswith("assert_")
            )
            for n in ast.walk(node)
        )
        has_raises = any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "raises"
            for n in ast.walk(node)
        )
        if not has_assert and not has_raises:
            offenders.append(node.name)
    return offenders


def _decorator_tail(decorator: ast.expr) -> str | None:
    """Return 'skip'/'skipif'/'xfail' for pytest.mark decorators, else None."""

    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    parts: list[str] = []
    while isinstance(target, ast.Attribute):
        parts.append(target.attr)
        target = target.value
    if isinstance(target, ast.Name):
        parts.append(target.id)
    parts.reverse()
    if len(parts) >= 3 and parts[-2] == "mark" and parts[-1] in {"skip", "skipif", "xfail"}:
        return parts[-1]
    return None


def _kwarg_constant(call: ast.Call, name: str) -> str | None:
    for kw in call.keywords:
        if (
            kw.arg == name
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            return kw.value.value
    return None


def find_bad_skips(source: str) -> list[str]:
    """Describe skip/xfail usages violating the reason/predicate rule."""

    tree = ast.parse(source)
    problems: list[str] = []
    for node in _functions(tree):
        for decorator in node.decorator_list:
            kind = _decorator_tail(decorator)
            if kind is None:
                continue
            if kind == "skipif":
                condition = (
                    decorator.args[0]
                    if isinstance(decorator, ast.Call) and decorator.args
                    else None
                )
                if isinstance(condition, ast.Constant) and condition.value:
                    problems.append(f"{node.name}: skipif with constant-true condition")
                continue
            reason = (
                _kwarg_constant(decorator, "reason") if isinstance(decorator, ast.Call) else None
            )
            if reason is None or not _ISSUE_REF.search(reason):
                problems.append(f"{node.name}: {kind} without issue-referenced reason")
    return problems


def find_unused_helpers(source: str) -> list[str]:
    """Names of helper functions/classes defined but never referenced.

    Covers module-level helpers and helpers nested inside test functions
    (the unused ``_slow_workflow`` pattern). Fixture-decorated functions are
    exempt (pytest discovers them by name).
    """

    tree = ast.parse(source)
    definitions: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if stmt.name.startswith("test_"):
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                _decorator_tail(d) == "fixture"
                or (isinstance(d, ast.Attribute) and d.attr == "fixture")
                or (isinstance(d, ast.Name) and d.id == "fixture")
                for d in stmt.decorator_list
            ):
                continue
            definitions.append(stmt)
    for node in _functions(tree):
        if not node.name.startswith("test_"):
            continue
        stack: list[ast.AST] = list(node.body)
        while stack:
            current = stack.pop()
            if isinstance(current, ast.ClassDef):
                continue  # methods of local classes are protocol, not helpers
            if (
                isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef))
                and current is not node
                and not current.name.startswith("test_")
            ):
                definitions.append(current)
            stack.extend(ast.iter_child_nodes(current))

    referenced: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            referenced.add(node.id)
        elif isinstance(node, ast.Attribute):
            referenced.add(node.attr)
    return sorted({d.name for d in definitions if d.name not in referenced})


def find_broad_raises(source: str) -> list[str]:
    """Describe ``pytest.raises(Exception)`` calls without ``match=``."""

    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != "raises" or not node.args:
            continue
        first = node.args[0]
        if (
            isinstance(first, ast.Name)
            and first.id in {"Exception", "BaseException"}
            and not any(kw.arg == "match" for kw in node.keywords)
        ):
            problems.append(f"broad raises({first.id}) without match= at line {node.lineno}")
    return problems


def shipped_modules() -> set[str]:
    modules: set[str] = set()
    for package in SHIPPED_PACKAGES:
        for path in (REPO_ROOT / package).rglob("*.py"):
            if path.name == "__init__.py" or path.name.startswith("_"):
                continue
            parts = path.relative_to(REPO_ROOT).with_suffix("").parts
            modules.add(".".join(parts))
    return modules


def covered_modules() -> set[str]:
    """Modules imported by (or string-referenced from) any non-protected test."""

    covered: set[str] = set()
    for path in _test_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    covered.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                covered.add(node.module)
                for alias in node.names:
                    covered.add(f"{node.module}.{alias.name}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                covered.add(node.value)
    return covered


def uncovered_modules() -> list[str]:
    covered = covered_modules()
    result = []
    for module in sorted(shipped_modules()):
        if not any(c == module or c.startswith(module + ".") or module in c for c in covered):
            result.append(module)
    return result


def _scan(checker: object) -> dict[str, list[str]]:
    findings: dict[str, list[str]] = {}
    for path in _test_files():
        found = checker(path.read_text(encoding="utf-8"))  # type: ignore[operator]
        if found:
            findings[path.name] = found
    return findings


# ---------------------------------------------------------------------------
# Synthetic offenders: each rule provably fires
# ---------------------------------------------------------------------------


def test_vacuous_checker_fires() -> None:
    assert find_vacuous_tests("def test_x():\n    pass\n") == ["test_x"]
    assert find_vacuous_tests("def test_y():\n    ...\n") == ["test_y"]
    assert find_vacuous_tests("async def test_z():\n    '''doc'''\n    return None\n") == ["test_z"]
    assert find_vacuous_tests("def test_ok():\n    assert 1 == 1\n") == []


def test_no_assertion_checker_fires() -> None:
    assert find_tests_without_assertions("def test_x():\n    compute()\n") == ["test_x"]
    assert find_tests_without_assertions("def test_ok():\n    assert compute()\n") == []
    assert find_tests_without_assertions("def test_ok():\n    assert_helper(compute())\n") == []
    assert (
        find_tests_without_assertions(
            "import pytest\ndef test_ok():\n    with pytest.raises(ValueError):\n        boom()\n"
        )
        == []
    )


def test_bad_skip_checker_fires() -> None:
    bare = "import pytest\n@pytest.mark.skip(reason='later')\ndef test_x():\n    pass\n"
    assert find_bad_skips(bare)
    good = "import pytest\n@pytest.mark.skip(reason='needs GPU #12')\ndef test_x():\n    pass\n"
    assert find_bad_skips(good) == []
    env = (
        "import pytest\n@pytest.mark.skipif(not ready, reason='no GPU')\ndef test_x():\n    pass\n"
    )
    assert find_bad_skips(env) == []
    const = "import pytest\n@pytest.mark.skipif(True, reason='x')\ndef test_x():\n    pass\n"
    assert find_bad_skips(const)


def test_unused_helper_checker_fires() -> None:
    src = "def _never_used():\n    pass\n\ndef test_x():\n    assert True\n"
    assert find_unused_helpers(src) == ["_never_used"]
    nested = "def test_x():\n    def _helper():\n        pass\n    assert True\n"
    assert find_unused_helpers(nested) == ["_helper"]
    used = "def helper():\n    pass\n\ndef test_x():\n    helper()\n    assert True\n"
    assert find_unused_helpers(used) == []


def test_broad_raises_checker_fires() -> None:
    src = "import pytest\ndef test_x():\n    with pytest.raises(Exception):\n        boom()\n"
    assert find_broad_raises(src)
    ok = (
        "import pytest\ndef test_x():\n"
        "    with pytest.raises(ValueError, match='x'):\n        boom()\n"
    )
    assert find_broad_raises(ok) == []


# ---------------------------------------------------------------------------
# Self-scans over the real suite
# ---------------------------------------------------------------------------


def test_no_vacuous_tests_in_suite() -> None:
    assert _scan(find_vacuous_tests) == {}


def test_no_assertionless_tests_in_suite() -> None:
    assert _scan(find_tests_without_assertions) == {}


def test_no_bad_skips_in_suite() -> None:
    assert _scan(find_bad_skips) == {}


def test_no_broad_raises_in_suite() -> None:
    assert _scan(find_broad_raises) == {}


def test_no_unused_helpers_in_suite() -> None:
    assert _scan(find_unused_helpers) == {}


def test_every_shipped_module_is_tested() -> None:
    assert uncovered_modules() == []
