import asyncio
import contextlib
import os
import platform
import signal
import subprocess
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from prompt_toolkit import PromptSession
from prompt_toolkit import print_formatted_text as print
from prompt_toolkit.patch_stdout import patch_stdout
from pydantic import BaseModel, Field
from pydantic_ai import (
    Agent,
    RunUsage,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

template_env = Environment(
    loader=FileSystemLoader(Path(__file__).parent.parent / "config"),
    enable_async=True,
)

system_template = template_env.get_template("system.md")
task_template = template_env.get_template("task.md")
output_template = template_env.get_template("output.md")


_default_model = OpenAIChatModel(
    model_name="gpt-oss:120b",
    provider=OpenAIProvider(base_url="http://localhost:11434/v1"),
)


class CommandRequest(BaseModel):
    reasoning_text: str = Field(
        description="reasoning text that explains your analysis and plan"
    )
    command: str = Field(description="bash command to execute")


coder = Agent[Any, CommandRequest](
    name="Pydatic Coder",
    instructions=system_template.render(),
    model=_default_model,
    output_type=CommandRequest,
)


async def _bash(
    command: str,
    env: dict,
    timeout: int,
) -> subprocess.CompletedProcess:
    """Like subprocess.run, but async and
    kills the whole process group on timeout
    so no children are orphaned."""

    # create_subprocess_shell accepts Popen kwargs like start_new_session
    process = await asyncio.create_subprocess_shell(
        command,
        cwd=os.getcwdb(),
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


async def amain():
    session = PromptSession(message="> ")
    with patch_stdout():
        history = []
        task = await session.prompt_async(multiline=True)
        prompt = await task_template.render_async(
            {"task": task.strip()} | platform.uname()._asdict(),
        )
        print(prompt)

        usage = RunUsage()

        def session_toolbar():
            return f"▲ {usage.input_tokens} (△ {100 * usage.cache_read_tokens / usage.input_tokens:.2f}%) ▼ {usage.output_tokens} (▽ {100 * usage.cache_write_tokens / usage.output_tokens:.2f}%)"

        while True:
            result = await coder.run(
                prompt,
                message_history=history,
                usage=usage,
            )
            request = result.output

            if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in request.command:
                break

            history = result.all_messages()
            prompt = await session.prompt_async(
                f"""{request.reasoning_text}

{request.command}

Press Enter or correction comment: """,
                bottom_toolbar=session_toolbar,
            )

            if prompt not in ("", "y", "yes"):
                # user wants to correct
                continue

            response = await _bash(
                command=request.command,
                env={},
                timeout=60,
            )

            print("-" * 80)
            print(response.returncode, response.stdout, response.stderr)
            print("-" * 80)

            prompt = await output_template.render_async(
                {
                    "returncode": response.returncode,
                    "stdout": response.stdout,
                    "stderr": response.stderr,
                }
            )

        print(usage)


def main():
    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        print("interrupted")
        exit(0)


if __name__ == "__main__":
    main()
