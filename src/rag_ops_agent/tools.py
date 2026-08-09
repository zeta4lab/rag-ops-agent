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

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from rag_ops_agent.retrieval import HybridRetriever

ToolHandler = Callable[..., dict[str, Any] | Awaitable[dict[str, Any]]]


class ToolNotFoundError(LookupError):
    pass


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    read_only: bool = True

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if not tool.read_only:
            raise ValueError("This starter only accepts read-only tools")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.openai_schema() for tool in self._tools.values()]

    async def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFoundError(f"Tool is not allowlisted: {name}")
        result = tool.handler(**arguments)
        if inspect.isawaitable(result):
            return await result
        return result


def build_default_tools(retriever: HybridRetriever) -> ToolRegistry:
    registry = ToolRegistry()

    def search_knowledge(query: str, limit: int = 4) -> dict[str, Any]:
        hits = retriever.search(query, limit=max(1, min(limit, 10)))
        return {
            "results": [
                {
                    "id": hit.document.id,
                    "title": hit.document.title,
                    "text": hit.document.text,
                    "score": round(hit.score, 6),
                }
                for hit in hits
            ]
        }

    def get_service_status(service: str) -> dict[str, Any]:
        return {
            "service": service,
            "status": "unknown",
            "source": "demo-backend",
            "message": "Connect a read-only status adapter for real data.",
        }

    registry.register(
        ToolDefinition(
            name="search_knowledge",
            description="Search public runbooks and operational guidance.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=search_knowledge,
        )
    )
    registry.register(
        ToolDefinition(
            name="get_service_status",
            description="Read the current status of a named demo service.",
            parameters={
                "type": "object",
                "properties": {"service": {"type": "string"}},
                "required": ["service"],
                "additionalProperties": False,
            },
            handler=get_service_status,
        )
    )
    return registry
