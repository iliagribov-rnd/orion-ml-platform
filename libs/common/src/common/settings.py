from pydantic import AnyHttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Infra
    database_url: str = "postgresql+asyncpg://orion:orion@localhost:5432/orion"
    redis_url: str = "redis://localhost:6379"
    kafka_bootstrap: str = "localhost:19092"
    otel_endpoint: AnyHttpUrl = "http://localhost:4318"  # type: ignore[assignment]

    # Native services
    ollama_base_url: AnyHttpUrl = "http://localhost:11434"  # type: ignore[assignment]
    mlflow_uri: AnyHttpUrl = "http://localhost:5000"  # type: ignore[assignment]

    # Internal service URLs
    gateway_base_url: AnyHttpUrl = "http://localhost:8001"  # type: ignore[assignment]
    inference_base_url: AnyHttpUrl = "http://localhost:8002"  # type: ignore[assignment]
    orchestrator_base_url: AnyHttpUrl = "http://localhost:8003"  # type: ignore[assignment]
    agent_base_url: AnyHttpUrl = "http://localhost:8004"  # type: ignore[assignment]
    mcp_server_url: AnyHttpUrl = "http://localhost:8005/mcp"  # type: ignore[assignment]

    # Observability
    log_level: str = "INFO"
    environment: str = "local"


settings = Settings()
