# AI Git Guard

Local CLI gatekeeper that reviews your `git diff` before you commit or open a Pull Request. It filters out noise and binary files, scans and redacts secrets offline, budgets LLM tokens into batches, runs structured AI code reviews, generates PR descriptions, and tracks token usage in a local SQLite audit log.

## Features

- **Offline Secret Guard:** Detects and redacts API keys (AWS, Google/Gemini `AIza` & `AQ.`, OpenAI, GitHub PAT), private key blocks, database passwords, and sensitive `.env` files *before* any diff is sent to an LLM.
- **Noise & Binary Filtering:** Automatically skips lock files, build artifacts (`dist/`, `build/`, `node_modules/`, `__pycache__/`), minified assets, and binary/media files, plus custom `ignore_patterns`.
- **Token Management & Batching:** Counts diff tokens via `tiktoken` (with length fallback), splits large diffs into parallel batches within `max_tokens_per_request`, skips oversized files safely, and supports `--dry-run` estimation at zero API cost.
- **Multi-Provider AI Review:** Supports **Gemini** (`google-genai`, default), **OpenAI**, and local **Ollama** (OpenAI-compatible). Enforces strict Pydantic v2 JSON schemas, anti-hallucination rules, custom project guidelines (`rules.md`), safety scoring (`0–100`), and Conventional Commit suggestions.
- **PR Description Generator:** Compares your current branch against a base branch (`main`/`master` or any ref) to produce a clean Markdown PR summary ready for GitHub/GitLab.
- **Audit History & Budget Tracking:** Persists every run to `~/.git-guard/history.db` (SQLite) with daily/monthly token budget monitoring and 80%/100% threshold warnings.
- **Git Pre-Commit Hook:** One-command installation (`install-hook` / `uninstall-hook`) compatible with Windows Git Bash, Linux, and macOS.

## Pipeline Overview

```text
git diff (-U3)
  -> Noise & Binary Filter
  -> Local Secret Scanner (offline redaction: [REDACTED_SECRET])
  -> Token Counter & Smart Batch Planner (tiktoken)
  -> Multi-Provider LLM Review (Gemini / OpenAI / Ollama)
  -> SQLite Audit Log + Rich Terminal Report
  -> Gatekeeper Exit Code (blocks on CRITICAL issues or low safety_score)
```

## Installation

### Global / Editable Install (Recommended for Daily Use)

```powershell
git clone [https://github.com/trieuduong27/ai-git-guard.git](https://github.com/trieuduong27/ai-git-guard.git)
cd ai-git-guard
pip install -e .
```

### Development Setup

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## API Key Configuration

`git-guard` loads environment variables from the repository's `.env` file first, then falls back to a global file at `~/.git-guard/.env` so you can use one API key across all local repositories.

```env
# Gemini (default provider)
GEMINI_API_KEY=your_gemini_api_key

# OpenAI (optional)
# OPENAI_API_KEY=your_openai_api_key
# OPENAI_BASE_URL=[https://api.openai.com/v1](https://api.openai.com/v1)

# Ollama local models (optional, no API cost)
# OLLAMA_BASE_URL=http://localhost:11434
```

On Windows PowerShell, you can copy a local `.env` to the global path:

```powershell
New-Item -ItemType Directory -Force "$HOME\.git-guard" | Out-Null
Copy-Item .env "$HOME\.git-guard\.env"
```

## CLI Commands

| Command | Description |
| :--- | :--- |
| `git-guard init [--force]` | Create a default `.gitguard.yaml` in the repository root. |
| `git-guard check [--all] [--dry-run]` | Run filtering, secret scanning, token batching, and AI review on staged changes (or staged + unstaged with `--all`). |
| `git-guard pr [--base <ref>] [--dry-run] [--raw] [-o <file>]` | Generate a structured Markdown Pull Request description comparing `HEAD` against a base branch. |
| `git-guard history [-n <limit>] [-r <repo>] [--id <id>]` | List past review runs from SQLite or inspect a full saved report by ID. |
| `git-guard usage [-r <repo>]` | View today, monthly, and all-time token consumption, estimated cost, and remaining budget. |
| `git-guard install-hook [--force]` | Install the managed Git `pre-commit` hook in the current repository. |
| `git-guard uninstall-hook` | Remove the AI Git Guard `pre-commit` hook. |
| `git-guard --version` | Print the installed version. |

### Common Examples

```powershell
# 1. Initialize config in a repository
git-guard init

# 2. Preview filtered files, secret scan, and estimated tokens without calling the LLM
git-guard check --dry-run

# 3. Review staged changes with AI
git add .
git-guard check

# 4. Review both staged and unstaged changes
git-guard check --all

# 5. Generate a Pull Request description (auto-detects main/master)
git-guard pr --raw
git-guard pr --base origin/main -o PR_DESCRIPTION.md

# 6. Inspect audit history and token budgets
git-guard history
git-guard history --id 1
git-guard usage

# 7. Automate reviews on every `git commit`
git-guard install-hook
# Bypass once if needed:
git commit --no-verify -m "wip: temporary commit"
```

## Configuration (`.gitguard.yaml`)

Run `git-guard init` to generate the default configuration file in your repository root:

```yaml
provider: gemini
model: gemini-3.5-flash-lite
max_tokens_per_request: 8000
daily_token_budget: 50000
monthly_token_budget: 1000000
llm_timeout_seconds: 60
max_parallel_requests: 4
min_safety_score: 60
block_on_critical: true
strict: false
rules_file: rules.md
ignore_patterns:
  - "*.lock"
  - "package-lock.json"
  - "dist/*"
  - "build/*"
  - "node_modules/*"
  - "__pycache__/*"
  - "*.min.js"
  - "*.min.css"
  - "*.svg"
  - "*.png"
```

### Key Options

- **`provider` / `model`:** Choose `gemini`, `openai`, or `ollama` and the target model name.
- **`block_on_critical`:** Exits with code `1` (blocking `git commit` when hooked) if any `CRITICAL` issue or local secret is found.
- **`min_safety_score`:** Minimum acceptable score (`0–100`). Multi-batch reviews use the minimum score across batches; local secrets cap the score at `20` (1 secret) or `0` (2+ secrets).
- **`strict`:** When `true`, skips the LLM call entirely if the local secret scanner detects any secret. When `false` (default), sends the redacted diff (`[REDACTED_SECRET]`) for logic review while still blocking on `CRITICAL`.
- **`rules_file`:** Optional Markdown file (e.g., `rules.md`) in the repo root whose coding standards are injected into the reviewer's system prompt.
- **`daily_token_budget` / `monthly_token_budget`:** Soft local budgets tracked by `git-guard usage` (warns at `>= 80%`). Set `0` to disable limits.

## Project Structure

```text
ai-git-guard/
├── src/git_guard/
│   ├── cli.py              # Typer CLI entry point & command orchestration
│   ├── config.py           # .gitguard.yaml loader & Pydantic validation
│   ├── diff_parser.py      # Unified diff parser & noise/binary filtering
│   ├── git_utils.py        # Git repository & diff helpers
│   ├── hooks.py            # Pre-commit hook installer/uninstaller
│   ├── llm_client.py       # Gemini, OpenAI & Ollama clients + report merging
│   ├── models.py           # Pydantic v2 schemas (issues, reports, audit records)
│   ├── pr_generator.py     # Branch diff & Markdown PR description generator
│   ├── reporter.py         # Rich terminal tables, panels & dashboards
│   ├── secret_scanner.py   # Offline regex secret detector & redactor
│   ├── storage.py          # SQLite audit log & usage aggregation
│   └── token_manager.py    # tiktoken counting & batch planning
├── tests/                  # Pytest unit & CLI end-to-end test suite
├── .env.example
└── pyproject.toml
```

## Running Tests

Tests run completely offline (mocking LLM calls and isolating SQLite via `GIT_GUARD_DB_PATH`):

```powershell
pytest
```