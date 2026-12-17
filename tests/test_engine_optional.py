"""The neural engine is an optional extra: the light path must not need it.

The engine (torch plus safetensors) lives in the ``engine`` extra of the
distribution. These checks pin the contract that makes that safe, and they are
read from the syntax trees so they hold on any host, with the engine installed
or not: importing the package must not drag the runtime in, the modules the CLI
and the verifier share must not import it at module level, and the one path
that genuinely decodes with a learned model must name the extra when it is
missing rather than leaking a bare import error.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
NEURO_SYMBOLIC = SRC / "neuro_symbolic"

# Names that must stay reachable without the engine: a grammar to read, a
# tokenizer, and the formal verifier that proves a grammar sound.
ENGINE_FREE_NAMES = ("Tokenizer", "PCFGrammar", "is_well_bracketed", "counter_signature")


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _runtime_import_names(tree: ast.Module) -> set[str]:
    """Names imported by the statements that execute when the module is imported.

    Function and class bodies are never entered because they run later, and an
    ``if TYPE_CHECKING:`` block is skipped because it exists only for the type
    checker and never executes.
    """
    names: set[str] = set()

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
            elif isinstance(node, ast.If):
                test = node.test
                typing_only = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                    isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
                )
                if not typing_only:
                    visit(node.body)
                    visit(node.orelse)
            elif isinstance(node, ast.Try):
                visit(node.body)
                for handler in node.handlers:
                    visit(handler.body)
                visit(node.orelse)
                visit(node.finalbody)

    visit(tree.body)
    return names


def _eager_engine_imports(path: Path) -> list[str]:
    """Every torch import in ``path`` that runs at import time."""
    return sorted(
        name
        for name in _runtime_import_names(_tree(path))
        if name == "torch" or name.startswith("torch.")
    )


def test_the_package_init_pulls_in_no_submodule_at_import_time() -> None:
    """``import neuro_symbolic`` must cost nothing: names resolve on first use.

    An eager re-export here is what made the engine unavoidable, because the
    package pulled the decoder in for a caller that only wanted a tokenizer.
    """
    tree = _tree(NEURO_SYMBOLIC / "__init__.py")
    eager = sorted(
        node.module or ""
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and (node.level or 0) > 0
    )
    assert eager == [], (
        "neuro_symbolic/__init__.py re-exports submodules eagerly again, which "
        "makes the engine extra unavoidable: " + ", ".join(eager)
    )


@pytest.mark.parametrize("name", ["grammar.py", "verification.py"])
def test_shared_modules_do_not_import_the_engine_at_module_level(name: str) -> None:
    """The CLI and the verifier import these, so they must not require the engine.

    ``grammar.py`` needs torch to read a model's parameters and nowhere else;
    ``verification.py`` only ever names the grammar type in an annotation.
    """
    found = _eager_engine_imports(NEURO_SYMBOLIC / name)
    assert found == [], (
        name + " imports the engine at module level again: " + ", ".join(found)
    )


def test_resolving_the_engine_free_names_does_not_import_torch() -> None:
    """The names a light program asks for resolve without touching the runtime."""
    import sys

    had_engine = "torch" in sys.modules
    import neuro_symbolic as package

    for name in ENGINE_FREE_NAMES:
        getattr(package, name)

    if not had_engine:
        # A test that ran earlier may have imported torch already; only a cold
        # process can tell that this path never reached for it.
        assert "torch" not in sys.modules


def test_the_generic_grammar_decodes_without_the_engine() -> None:
    """The default routing path is the built-in alphabet, so it needs no runtime."""
    import sys

    had_engine = "torch" in sys.modules
    from lingologos_orchestrator.lllayer_text import route_text

    result = route_text("the node opens a route to the target")

    assert result.grammar == "generic"
    assert result.valid
    if not had_engine:
        assert "torch" not in sys.modules


def test_the_dataset_path_names_the_extra_when_the_engine_is_missing(tmp_path: Path) -> None:
    """Without the engine, the dataset grammar says what to install, not what broke.

    A bare ``ModuleNotFoundError: No module named 'torch'`` leaves the reader
    with a name and no remedy; the honest error names the extra instead.
    """
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("the engine is installed on this host")

    from lingologos_orchestrator.lllayer_text import DatasetGrammarRouter, TextRoutingError

    with pytest.raises(TextRoutingError) as caught:
        DatasetGrammarRouter(tmp_path)

    assert "lingologos[engine]" in str(caught.value)