# AgentBench pull-request gate. Keep commands aligned with README.md.
load("@hive//ci.star", "standard_ci")
load("@hive//checks.star", "checks")

CI_IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm"
CI_INPUTS = ["**/*.py", "pyproject.toml", "uv.lock"]
SETUP = "uv sync --extra dev --frozen"

hive.pipeline(**standard_ci(
    gate = checks.lint(
        cmd = SETUP + " && uv run ruff check . && uv run ruff format --check .",
        image = CI_IMAGE,
        inputs = CI_INPUTS,
    ),
    tests = checks.test(
        cmd = SETUP + " && uv run pytest",
        image = CI_IMAGE,
        inputs = CI_INPUTS,
        coverage = False,
    ),
    with_cron = False,
))
