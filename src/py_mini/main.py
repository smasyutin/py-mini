import asyncio
import contextlib
import datetime
import os
import platform
import shutil
import signal
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, TypedDict

import genai_prices
from halo import Halo
from jinja2 import Template
from prompt_toolkit import HTML, PromptSession, print_formatted_text
from prompt_toolkit.history import FileHistory
from prompt_toolkit.patch_stdout import patch_stdout
from pydantic import Field
from pydantic_ai import (
    Agent,
    RunUsage,
)
from pydantic_ai.capabilities import Thinking
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


class CommandRequest(TypedDict):
    reasoning_text: Annotated[
        str,
        Field(
            description="reasoning text that explains your analysis and plan"
        ),
    ]
    command: Annotated[str, Field(description="bash command to execute")]


root_config_path = Path("~/.config/py-mini/")

DEFAULT_BASH_ENV: dict[str, str] = {
    "NO_COLOR": "1",
    "CLICOLOR": "0",
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "BAT_PAGER": "cat",
    "GIT_TERMINAL_PROMPT": "0",
}


def discover_tools(configured_tools: list[str]) -> list[str]:
    return [name for name in configured_tools if shutil.which(name)]


@dataclass
class RuntimeConfig:
    agent: Agent[Any, CommandRequest]
    model_ref: str
    task_template: Template
    output_template: Template
    stop_command: str
    history_file: Path
    available_tools: list[str]


def init() -> RuntimeConfig:
    _config_file = (root_config_path / "config" / "py-mini.toml").expanduser()
    if not _config_file.exists():
        _config_file = Path(__file__).parent.parent / "config" / "py-mini.toml"

    with open(_config_file, "rb") as f:
        settings = tomllib.load(f)

    agent_settings = settings["agent"]

    task_template = Template(agent_settings["task_template"])
    output_template = Template(agent_settings["output_template"])
    system_template = Template(agent_settings["system_template"])

    model_settings = settings["model"]

    agent = Agent[Any, CommandRequest](
        name="Pydatic Coder",
        instructions=system_template.render(),
        model=OpenAIChatModel(
            model_name=model_settings["name"],
            provider=OpenAIProvider(
                base_url=model_settings["base_url"],
                api_key=model_settings["api_key"],
            ),
        ),
        output_type=CommandRequest,
        capabilities=[Thinking(effort=model_settings["thinking_level"])],
    )
    model_ref = model_settings["name"].split("/")[-1]
    stop_command = agent_settings["stop_command"]

    history_file = (root_config_path / "history").expanduser()
    available_tools = discover_tools(
        settings.get("tools", {}).get("discover", [])
    )

    return RuntimeConfig(
        agent=agent,
        model_ref=model_ref,
        task_template=task_template,
        output_template=output_template,
        stop_command=stop_command,
        history_file=history_file,
        available_tools=available_tools,
    )


async def _bash(
    command: str,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
) -> subprocess.CompletedProcess:
    """Like subprocess.run, but async and
    kills the whole process group on timeout
    so no children are orphaned."""

    # create_subprocess_shell accepts Popen kwargs like start_new_session
    process = await asyncio.create_subprocess_shell(
        command,
        cwd=cwd,
        env=os.environ | env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=os.name == "posix",
    )

    try:
        # wait_for enforces the timeout asynchronously
        stdout_bytes, _ = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout,
        )

        # asyncio subprocesses return bytes; we must decode them manually
        stdout = (
            stdout_bytes.decode("utf-8", errors="replace")
            if stdout_bytes
            else ""
        )

    except TimeoutError, asyncio.CancelledError:
        # Kill the process (and its group on POSIX)
        if os.name == "posix":
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        else:
            with contextlib.suppress(ProcessLookupError):
                process.kill()

        # Drain the remaining output
        stdout_bytes, _ = await process.communicate()
        stdout = (
            stdout_bytes.decode("utf-8", errors="replace")
            if stdout_bytes
            else ""
        )

        return subprocess.CompletedProcess(
            command,
            process.returncode or 0,
            stdout=stdout,
            stderr="Execution time out",
        )

    return subprocess.CompletedProcess(
        command,
        process.returncode or 0,
        stdout=stdout,
    )


async def amain(cwd: Path):
    if not cwd.exists():
        raise ValueError(f"{cwd} does not exists")

    line_width = 88
    runtime_config = init()

    def _horizontal_line():
        print_formatted_text(HTML(f"<ansigray>{'-' * line_width}</ansigray>"))

    print_formatted_text("Please provide the task:")
    session = PromptSession(
        message="> ",
        history=FileHistory(filename=runtime_config.history_file),
    )
    with patch_stdout():
        history = []
        task = await session.prompt_async(multiline=True)
        prompt = runtime_config.task_template.render(
            {
                "task": task.strip(),
                "stop_command": runtime_config.stop_command,
                "available_tools": runtime_config.available_tools,
            }
            | platform.uname()._asdict(),
        )
        _horizontal_line()

        usage = RunUsage()
        step = 0
        start_ts = datetime.datetime.now()

        def session_toolbar():
            try:
                total_price = genai_prices.calc_price(
                    usage=usage, model_ref=runtime_config.model_ref
                ).total_price
            except Exception:
                # if model_ref not found
                total_price = -1.0

            duration = datetime.datetime.now() - start_ts

            return (
                f"{runtime_config.model_ref} "
                f"▲ {usage.input_tokens} "
                f"(△ {100 * usage.cache_read_tokens / usage.input_tokens:.2f}%) "
                f"▼ {usage.output_tokens} "
                f"(▽ {100 * usage.cache_write_tokens / usage.output_tokens:.2f}%) "
                f"${total_price:.2f} ⏱ {duration} ↷{step:02d}"
            )

        while True:
            step += 1
            start_ts = datetime.datetime.now()
            with Halo(
                text="Thinking...",
                spinner="bouncingBall",
            ):
                result = await runtime_config.agent.run(
                    prompt,
                    message_history=history,
                    usage=usage,
                )

            request = result.output

            print_formatted_text(
                request["reasoning_text"], "\n\n", request["command"], "\n"
            )
            if runtime_config.stop_command in request["command"]:
                break

            history = result.all_messages()
            prompt = await session.prompt_async(
                "Press 'Enter' to continue or provide correction: ",
                multiline=False,
                bottom_toolbar=session_toolbar,
            )

            if prompt not in ("", "y", "yes"):
                # user wants to correct
                continue

            response = await _bash(
                command=request["command"],
                cwd=cwd,
                env=DEFAULT_BASH_ENV,
                timeout=600,
            )

            _horizontal_line()

            print_formatted_text(response.stdout)
            if response.stderr:
                print_formatted_text(
                    HTML(f"<ansired>{response.stderr}</ansired>")
                )

            return_code_string = f"<b>exit code: {response.returncode}</b>"
            if response.returncode != 0:
                return_code_string = f"<ansired>{return_code_string}</ansired>"

            print_formatted_text(HTML(return_code_string))

            _horizontal_line()

            prompt = runtime_config.output_template.render(
                {
                    "returncode": response.returncode,
                    "stdout": response.stdout,
                    "stderr": response.stderr,
                }
            )

        print_formatted_text(session_toolbar())


def main():
    try:
        asyncio.run(amain(cwd=Path.cwd()))
    except KeyboardInterrupt:
        print("interrupted")
        exit(0)
    except Exception as e:
        print(e)
        exit(1)


if __name__ == "__main__":
    main()
