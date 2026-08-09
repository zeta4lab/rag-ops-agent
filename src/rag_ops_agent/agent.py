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

import json
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from rag_ops_agent.retrieval import HybridRetriever
from rag_ops_agent.tools import ToolRegistry

SYSTEM_PROMPT = """You are a read-only operations assistant.
Use the supplied public runbook excerpts when relevant and cite their source IDs.
Never claim that a demo tool changed a system. Refuse requests to execute shell commands,
change infrastructure, or expose credentials. Ask for human review before any real action.
"""


@dataclass(frozen=True)
class ToolEvent:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass(frozen=True)
class AgentResult:
    answer: str
    sources: list[str] = field(default_factory=list)
    tool_events: list[ToolEvent] = field(default_factory=list)


class OpsAgent:
    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str,
        retriever: HybridRetriever,
        tools: ToolRegistry,
        retrieval_top_k: int = 4,
        max_tool_steps: int = 3,
    ) -> None:
        self.client = client
        self.model = model
        self.retriever = retriever
        self.tools = tools
        self.retrieval_top_k = retrieval_top_k
        self.max_tool_steps = max_tool_steps

    async def run(self, query: str) -> AgentResult:
        hits = self.retriever.search(query, limit=self.retrieval_top_k)
        sources = [hit.document.id for hit in hits]
        context = "\n\n".join(
            f"[source:{hit.document.id}]\n{hit.document.text}" for hit in hits
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": f"Retrieved context:\n{context or '(none)'}"},
            {"role": "user", "content": query},
        ]
        events: list[ToolEvent] = []

        for _ in range(self.max_tool_steps + 1):
            completion = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools.schemas(),
                tool_choice="auto",
            )
            message = completion.choices[0].message
            if not message.tool_calls:
                return AgentResult(
                    answer=message.content or "The model returned an empty response.",
                    sources=sources,
                    tool_events=events,
                )

            messages.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls:
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                result = await self.tools.execute(call.function.name, arguments)
                events.append(ToolEvent(call.function.name, arguments, result))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        return AgentResult(
            answer="Stopped after reaching the configured tool-step limit.",
            sources=sources,
            tool_events=events,
        )
