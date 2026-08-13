# py-mini

A pydantic-stack based SWE-agent-mini — an AI-powered coding assistant that solves programming tasks by executing bash commands.

## Overview

`py-mini` is an interactive CLI tool that leverages [pydantic-ai](https://ai.pydantic.dev/) to act as an autonomous coding agent. You provide a task description, and the agent reasons through the problem, executes commands, and iterates until the task is complete.

## Features

- 🤖 **AI-Powered**: Uses pydantic-ai with OpenAI-compatible models for intelligent code generation
- 🧠 **Thinking Capability**: Supports structured reasoning with configurable thinking levels
- 💰 **Cost Tracking**: Real-time token usage and cost estimation via `genai_prices`
- 🎨 **Interactive CLI**: Rich terminal interface with `prompt-toolkit` and `halo` spinners
- ⚙️ **Configurable**: Template-based system, task, and output formatting
- 🐧 **Cross-Platform**: Works on Linux, macOS, and Windows

## Installation

### Prerequisites

- Python 3.14+
- An OpenAI-compatible API endpoint (e.g., Ollama, vLLM, OpenAI)

### Setup

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the repository
git clone <repository-url>
cd py-mini

# Install dependencies using uv
uv sync
```

## Usage

Run the tool from the project directory:

```bash
uv run py-mini
```

The agent will prompt you to enter a task. After providing your task, the agent will:

1. Analyze the problem
2. Execute bash commands to solve it
3. Display results and reasoning
4. Iterate until the task is complete

### Example Session

```
Please provide the task:
> Update README.md of this project

────────────────────────────────────────────────────────────────────────────────────────────────────────
reasoning text that explains your analysis and plan

bash command to execute

────────────────────────────────────────────────────────────────────────────────────────────────────────
<command output>
────────────────────────────────────────────────────────────────────────────────────────────────────────
Press 'Enter' to continue or provide correction:
```

## Configuration

### Model Settings

Edit `src/config/py-mini.toml` to configure the AI model:

```toml
[model]
name = "gemma-4-26B-A4B-qat"
thinking_level = "medium"
base_url = "http://localhost:11434/v1"
api_key = "doesntmatter"
```

### Custom Templates

The agent uses Jinja2 templates for system instructions, task formatting, and output parsing. These can be customized in the config file.

### User Configuration

User-specific settings are stored in `~/.config/py-mini/config/py-mini.toml`.

## Dependencies

### Runtime

| Package | Description |
|---------|-------------|
| `pydantic-ai-slim[openai]` | AI agent framework |
| `halo` | Terminal spinners |
| `jinja2` | Template engine |
| `prompt-toolkit` | Interactive CLI |

### Development

| Package | Description |
|---------|-------------|
| `ruff` | Fast Python linter and formatter |
| `ty` | Type checking |

## Tech Stack

- **Python**: 3.14+
- **Build Tool**: setuptools
- **Package Manager**: uv
- **Linter/Formatter**: ruff
- **Type Checker**: ty

## License

This project is provided as-is for internal use.

## Author

Built with ❤️ using the pydantic ecosystem.
