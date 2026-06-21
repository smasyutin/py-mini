from contextvars import ContextVar
import contextvars
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit import PromptSession
import platform
from pydantic_ai.capabilities import HandleDeferredToolCalls
from jinja2 import Environment, FileSystemLoader
import os
import asyncio
import subprocess
from http import HTTPStatus
from pathlib import Path
from typing import Any
from prompt_toolkit import print_formatted_text as print


import asyncio
import os
import signal
import subprocess

from pydantic import BaseModel, Field
from pydantic_ai import (
    Agent,
    RunUsage,
    ToolOutput,
    DeferredToolRequests,
    DeferredToolResults,
    AgentRunResult,
    CallDeferred,
    ToolReturn,
    RunContext,
    ToolDenied,
    ToolApproved,
    ApprovalRequired,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

current_session: ContextVar[PromptSession] = ContextVar("current_session")

template_env = Environment(
    loader=FileSystemLoader(Path(__file__).parent.parent / "config"),
    enable_async=True,
)

system_template = template_env.get_template("system.md")
output_template = template_env.get_template("output.md")


_default_model = OpenAIChatModel(
    model_name="gpt-oss:120b",
    provider=OpenAIProvider(base_url="http://localhost:11434/v1"),
)


class BashRequest(BaseModel):
    reasoning_text: str = Field(
        description="reasoning text that explains your analysis and plan"
    )
    command: str = Field(description="bash command to execute")


async def approve(request: BashRequest) -> ToolApproved | ToolDenied:
    session = current_session.get()
    user_text = await session.prompt_async(
        f"""{request.reasoning_text}

{request.command}

Press Enter or correction comment: """,
        multiline=False,
    )

    if user_text.strip() in ("", "y", "yes"):
        return ToolApproved()

    return ToolDenied(message=user_text)


async def handle_deferred(
    _: RunContext[None], requests: DeferredToolRequests
) -> DeferredToolResults:
    return requests.build_results(
        approvals={
            call.tool_call_id: await approve(
                requests.metadata[call.tool_call_id]["request"]
            )
            for call in requests.approvals
        }
    )


coder = Agent[Any, str](
    name="Pydatic Coder",
    instructions="""
You are an experienced software engineer and unix shell power user.
""",
    model=_default_model,
    capabilities=[HandleDeferredToolCalls(handler=handle_deferred)],
)


async def _bash(command: str, timeout: int = 60) -> subprocess.CompletedProcess:
    env = {}

    """Like subprocess.run, but async and kills the whole process group on timeout so no children are orphaned."""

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

    except (asyncio.TimeoutError, asyncio.CancelledError):
        # Kill the process (and its group on POSIX)
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # Process might have just exited
        else:
            try:
                process.kill()
            except ProcessLookupError:
                pass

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


@coder.tool(
    description="Execute bash command",
)
async def bash_tool(ctx: RunContext, request: BashRequest) -> ToolReturn:
    if not ctx.tool_call_approved:
        raise ApprovalRequired(metadata={"request": request})

    result = await _bash(request.command)

    print("-" * 80)
    print(result.returncode)
    print(result.stderr)
    print(result.stdout)
    print("-" * 80)

    content = await output_template.render_async(
        {
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    )

    return ToolReturn(return_value=result.returncode, content=content)


async def amain():
    session = PromptSession(message="> ")
    with current_session.set(session), patch_stdout():  # ty:ignore[invalid-context-manager]
        history = []
        task = await session.prompt_async(multiline=True)
        prompt = await system_template.render_async(
            {"task": task.strip()} | platform.uname()._asdict(),
        )

        print(prompt)

        usage = RunUsage()
        while True:
            result = await coder.run(
                prompt.strip(),
                message_history=history,
                usage=usage,
            )
            history = result.all_messages()

            print(result.output)

            if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in result.output:
                break

            prompt = await session.prompt_async(multiline=False)

        print(usage)

def main():
    asyncio.run(amain())

if __name__ == "__main__":
    main()
