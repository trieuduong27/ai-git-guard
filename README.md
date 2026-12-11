# AI Git Guard

Local CLI gatekeeper that reviews your `git diff`, filters noise/binary files, scans for secrets locally, manages LLM token budgets, and produces structured code review reports right in your terminal.

## Installation (Development)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
```

## Quick Usage (Milestone 1)

```powershell
# Create default .gitguard.yaml in your repo root
git-guard init

# Inspect staged changes after filtering noise/binary files
git-guard check

# Include unstaged changes as well
git-guard check --all
```

## Running Tests

```powershell
.\.venv\Scripts\pytest
```
