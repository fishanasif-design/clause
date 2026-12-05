from __future__ import annotations

import aiosqlite
from uuid import uuid4

from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.core.config import get_settings
from app.llm.models import get_chat_model
from app.middleware.stacks import default_stack
from app.prompts.loader import get_prompt
from app.rag.vectorstore import get_vector_store
from app.schemas.agent import AgentReply, Source, ToolCall
from app.tools.knowledge.handbook import file_search
from app.tools.mcp.orders import orders_mcp


class ClauseAgent:

    def __init__(
        self,
        checkpointer: AsyncSqliteSaver,
        order_tools: list,
    ) -> None:

        self.checkpointer = checkpointer
        self.order_tools = order_tools

        self.settings = get_settings()

        self.store = get_vector_store(
            settings=self.settings
        )

        self.agent = create_agent(
            model=get_chat_model(
                settings=self.settings
            ),
            tools=[
                file_search(
                    store=self.store,
                    top_k=self.settings.top_k,
                ),
                *self.order_tools,
            ],
            system_prompt=get_prompt(
                name="support/system",
                version=self.settings.system_prompt_version,
            ),
            middleware=default_stack(self.settings),
            checkpointer=self.checkpointer,
        )


    @classmethod
    async def create(cls) -> ClauseAgent:

        conn = await aiosqlite.connect(
            "memory.db"
        )

        async with orders_mcp() as mcp:
            order_tools = await mcp.list_tools()

        return cls(
            checkpointer=AsyncSqliteSaver(conn),
            order_tools=order_tools,
        )


    async def ask(
        self,
        question: str,
        thread_id: str | None = None,
    ) -> AgentReply:

        thread_id = thread_id or str(uuid4())

        result = await self.agent.ainvoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config={
                "configurable": {
                    "thread_id": thread_id
                }
            },
        )

        messages = result["messages"]

        tool_calls = []
        sources = []

        for message in messages:

            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    tool_calls.append(
                        ToolCall(
                            name=call["name"],
                            args=call["args"],
                        )
                    )

            if isinstance(message, ToolMessage):
                if getattr(message, "artifact", None):
                    sources.extend(message.artifact)


        return AgentReply(
            answer=messages[-1].text,
            thread_id=thread_id,
            tool_calls=tool_calls,
            sources=sources,
        )


    async def close(self):

        await self.checkpointer.conn.close()
        self.store.client.close()