.PHONY: install seed run run-openai serve-mcp test lint format typecheck check clean

# Install all dependencies (incl. dev + openai extras) into a uv-managed venv.
install:
	uv sync --all-extras

# Seed the file-backed CRM database from data/seed/*.json.
seed:
	uv run sales-research-agent seed

# Run a research session against a seeded account (Claude provider).
run:
	uv run sales-research-agent research "Acme Robotics"

# Same, via the OpenAI Agents SDK mirror.
run-openai:
	LLM_PROVIDER=openai uv run sales-research-agent research "Acme Robotics"

# Launch the custom MCP server over stdio (for MCP Inspector / Claude Desktop).
serve-mcp:
	uv run sales-research-agent serve-mcp

# Run the offline test suite with coverage (fails under 85%).
test:
	uv run pytest --cov --cov-report=term-missing --cov-fail-under=85

lint:
	uv run ruff check .

format:
	uv run ruff format .

format-check:
	uv run ruff format --check .

typecheck:
	uv run mypy

# Everything CI runs, locally.
check: lint format-check typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} +
