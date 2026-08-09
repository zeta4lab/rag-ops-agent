from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from RAG_OPS_* environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_OPS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "rag-ops-agent"
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "local-development-key"
    llm_model: str = "local-model"
    knowledge_dir: Path = Path("examples/knowledge")
    retrieval_top_k: int = Field(default=4, ge=1, le=20)
    max_tool_steps: int = Field(default=3, ge=0, le=8)
