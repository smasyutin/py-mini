import asyncio
import tomllib
from pathlib import Path

from jinja2 import Template
from pytest import MonkeyPatch

from py_mini.main import DEFAULT_BASH_ENV, _bash, discover_tools

CONFIG_PATH = Path(__file__).parent.parent / "src" / "config" / "py-mini.toml"


def _load_task_template() -> Template:
    with open(CONFIG_PATH, "rb") as f:
        settings = tomllib.load(f)
    return Template(settings["agent"]["task_template"])


def test_discover_tools_filters_missing_binaries(monkeypatch: MonkeyPatch) -> None:
    installed = {"rg", "git", "scc"}
    monkeypatch.setattr(
        "py_mini.main.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in installed else None,
    )

    assert discover_tools(["rg", "ast-grep", "scc", "git"]) == ["rg", "scc", "git"]


def test_discover_tools_returns_empty_when_none_installed(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr("py_mini.main.shutil.which", lambda _name: None)

    assert discover_tools(["rg", "fd"]) == []


def test_task_template_renders_available_tools() -> None:
    template = _load_task_template()
    rendered = template.render(
        task="Fix the bug",
        stop_command="echo DONE",
        system="Darwin",
        release="24.0",
        version="1",
        machine="arm64",
        available_tools=["rg", "fd"],
    )

    assert "<available_tools>\nrg\nfd\n</available_tools>" in rendered


def test_task_template_omits_available_tools_when_empty() -> None:
    template = _load_task_template()
    rendered = template.render(
        task="Fix the bug",
        stop_command="echo DONE",
        system="Darwin",
        release="24.0",
        version="1",
        machine="arm64",
        available_tools=[],
    )

    assert "<available_tools>" not in rendered
    assert "</available_tools>" not in rendered


def test_bash_applies_default_env_and_devnull_stdin(tmp_path: Path) -> None:
    env_result = asyncio.run(
        _bash(
            command=(
                'printf "%s|%s|%s" "$NO_COLOR" "$GIT_PAGER" "$GIT_TERMINAL_PROMPT"'
            ),
            cwd=tmp_path,
            env=DEFAULT_BASH_ENV,
            timeout=5,
        )
    )
    assert env_result.returncode == 0
    assert env_result.stdout == "1|cat|0"

    stdin_result = asyncio.run(
        _bash(
            command="cat",
            cwd=tmp_path,
            env=DEFAULT_BASH_ENV,
            timeout=5,
        )
    )
    assert stdin_result.returncode == 0
    assert stdin_result.stdout == ""
