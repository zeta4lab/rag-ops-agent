# Copyright 2026 Zeta4Lab
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
