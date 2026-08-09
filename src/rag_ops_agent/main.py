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

from openai import AsyncOpenAI

from rag_ops_agent.agent import OpsAgent
from rag_ops_agent.api import create_app
from rag_ops_agent.config import Settings
from rag_ops_agent.retrieval import HybridRetriever, load_markdown_documents
from rag_ops_agent.tools import build_default_tools


def build_app():
    settings = Settings()
    documents = load_markdown_documents(settings.knowledge_dir)
    retriever = HybridRetriever(documents)
    tools = build_default_tools(retriever)
    client = AsyncOpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
    agent = OpsAgent(
        client=client,
        model=settings.llm_model,
        retriever=retriever,
        tools=tools,
        retrieval_top_k=settings.retrieval_top_k,
        max_tool_steps=settings.max_tool_steps,
    )
    return create_app(agent, model_name=settings.llm_model)


app = build_app()


def run() -> None:
    import uvicorn

    uvicorn.run("rag_ops_agent.main:app", host="0.0.0.0", port=8080, reload=False)


if __name__ == "__main__":
    run()
