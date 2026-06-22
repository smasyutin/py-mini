import asyncio
import contextlib
import datetime
import os
import platform
import signal
import subprocess
from pathlib import Path
from typing import Any

import genai_prices
from jinja2 import Template
from prompt_toolkit import PromptSession
from prompt_toolkit import print_formatted_text as print
from prompt_toolkit.patch_stdout import patch_stdout
from pydantic import BaseModel, Field
from pydantic_ai import (
    Agent,
    RunUsage,
)
from pydantic_ai.capabilities import Thinking
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ThinkingLevel
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


class AgentSettings(BaseModel):
    system_template: str
    task_template: str
    output_template: str
    stop_command: str = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


class ModelSerrings(BaseModel):
    name: str = "gpt-5.4-mini"
    thinking_level: ThinkingLevel = "medium"
    base_url: str | None = None
    api_key: str = "doesntmatter"


_home_config = Path("~/.config/py-mini").expanduser()
_config_base_path = (
    _home_config if _home_config.exists() else Path(__file__).parent.parent
)

_config_file = _config_base_path / "config" / "py-mini.yaml"


class PyMiniSettings(BaseSettings):
    agent: AgentSettings
    model: ModelSerrings

    model_config = SettingsConfigDict(yaml_file=_config_file)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (YamlConfigSettingsSource(settings_cls),)


class CommandRequest(BaseModel):
    reasoning_text: str = Field(
        description="reasoning text that explains your analysis and plan"
    )
    command: str = Field(description="bash command to execute")


def init() -> tuple[Agent[Any, CommandRequest], str, Template, Template, str]:
    settings = PyMiniSettings()  # ty:ignore[missing-argument]

    task_template = Template(settings.agent.task_template)
    output_template = Template(settings.agent.output_template)

    system_template = Template(settings.agent.system_template)
    agent = Agent[Any, CommandRequest](
        name="Pydatic Coder",
        instructions=system_template.render(),
        model=OpenAIChatModel(
            model_name=settings.model.name,
            provider=OpenAIProvider(
                base_url=settings.model.base_url,
                api_key=settings.model.api_key,
            ),
        ),
        output_type=CommandRequest,
        capabilities=[Thinking(effort=settings.model.thinking_level)],
    )
    model_ref = settings.model.name.split("/")[-1]
    stop_command = settings.agent.stop_command

    return (agent, model_ref, task_template, output_template, stop_command)


async def _bash(
    command: str,
    cwd: Path,
    env: dict,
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
        stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""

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
        stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""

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
    (coder, model_ref, task_template, output_template, stop_command) = init()

    print("Please provide the task:")
    session = PromptSession(message="> ")
    with patch_stdout():
        history = []
        task = await session.prompt_async(multiline=True)
        prompt = task_template.render(
            {
                "task": task.strip(),
                "stop_command": stop_command,
            }
            | platform.uname()._asdict(),
        )
        print("-" * line_width)

        usage = RunUsage()
        step = 0
        start_ts = datetime.datetime.now()

        def session_toolbar():
            try:
                total_price = genai_prices.calc_price(
                    usage=usage, model_ref=model_ref
                ).total_price
            except Exception:
                # if model_ref not found
                total_price = -1.0

            duration = datetime.datetime.now() - start_ts

            return (
                f"{model_ref} "
                f"▲ {usage.input_tokens} "
                f"(△ {100 * usage.cache_read_tokens / usage.input_tokens:.2f}%) "
                f"▼ {usage.output_tokens} "
                f"(▽ {100 * usage.cache_write_tokens / usage.output_tokens:.2f}%) "
                f"${total_price:.2f} ⏱ {duration} ↷{step:02d}"
            )

        while True:
            result = await coder.run(
                prompt,
                message_history=history,
                usage=usage,
            )
            request = result.output

            print(request.reasoning_text, "\n\n", request.command, "\n")
            if stop_command in request.command:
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
                command=request.command,
                cwd=cwd,
                env={},
                timeout=60,
            )

            print("-" * line_width)
            print(response.returncode, response.stdout, response.stderr)
            print("-" * line_width)

            prompt = output_template.render(
                {
                    "returncode": response.returncode,
                    "stdout": response.stdout,
                    "stderr": response.stderr,
                }
            )

            step += 1
            start_ts = datetime.datetime.now()

        print(usage)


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
