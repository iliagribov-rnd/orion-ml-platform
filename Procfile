gateway: uv run uvicorn gateway.main:app --port 8001 --reload --app-dir services/gateway/src
inference: uv run uvicorn inference.main:app --port 8002 --reload --app-dir services/inference/src
orchestrator: uv run uvicorn orchestrator.main:app --port 8003 --reload --app-dir services/orchestrator/src
agent: uv run uvicorn agent.main:app --port 8004 --reload --app-dir services/agent/src
mcp: uv run --group mcp python -m mcp_servers.server
mlflow: uv run --group eval mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///./data/mlflow.db --default-artifact-root ./data/mlflow-artifacts
