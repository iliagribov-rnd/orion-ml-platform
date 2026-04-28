"""LangGraph граф агента: planner → tool_executor → synthesizer.

Учебная реализация. State хранит messages, текущий план шагов и результаты тулзов.
LLM ходит в Gateway (`/v1/chat/completions`), тулзы — в MCP-сервер по HTTP.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Annotated, TypedDict

import structlog
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from common.settings import settings

logger = structlog.get_logger()


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    plan: list[str]
    tool_results: list[dict]
    current_step: int


def _llm(model: str = "qwen2.5:7b", temperature: float = 0.0) -> ChatOpenAI:
    # Через Gateway: OpenAI-compatible /v1/chat/completions проксируется в Ollama.
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        base_url=f"{str(settings.gateway_base_url).rstrip('/')}/v1",
        api_key="not-needed",  # Ollama не проверяет
    )


async def load_tools() -> list[BaseTool]:
    client = MultiServerMCPClient(
        {
            "orion": {
                "url": str(settings.mcp_server_url),
                "transport": "streamable_http",
            }
        }
    )
    return await client.get_tools()


PLANNER_PROMPT = """Ты — ассистент ML-инженера. У тебя есть инструменты:
{tool_list}

Разбей задачу пользователя на 1-3 коротких шага. Каждый шаг — что нужно сделать.
Верни строго JSON-массив строк, без пояснений.
Пример: ["найти упоминания батчинга", "написать summary"]"""


async def planner_node(state: AgentState, tools: list[BaseTool]) -> AgentState:
    user_msg = state["messages"][-1].content if state["messages"] else ""
    tool_list = "\n".join(f"- {t.name}: {t.description}" for t in tools)
    llm = _llm()
    resp = await llm.ainvoke(
        [
            SystemMessage(content=PLANNER_PROMPT.format(tool_list=tool_list)),
            HumanMessage(content=str(user_msg)),
        ]
    )
    raw = str(resp.content).strip()
    # Срезаем возможные ```json ... ``` обёртки.
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    try:
        plan = json.loads(raw)
        if not isinstance(plan, list):
            plan = [str(raw)]
    except json.JSONDecodeError:
        plan = [str(raw)]
    return {"plan": [str(s) for s in plan], "current_step": 0}  # type: ignore[typeddict-item]


TOOL_PROMPT = """Текущий шаг: {step}

Доступные инструменты: {tool_names}

Если для шага нужен инструмент, верни JSON: {{"tool": "имя", "args": {{...}}}}
Если инструмент не нужен — верни {{"tool": null, "answer": "короткий ответ"}}.
Только JSON, без пояснений."""


async def tool_executor_node(state: AgentState, tools: list[BaseTool]) -> AgentState:
    step_idx = state["current_step"]
    plan = state["plan"]
    if step_idx >= len(plan):
        return {"current_step": step_idx}  # type: ignore[typeddict-item]

    step = plan[step_idx]
    tool_names = ", ".join(t.name for t in tools)
    llm = _llm()
    resp = await llm.ainvoke(
        [
            SystemMessage(content=TOOL_PROMPT.format(step=step, tool_names=tool_names)),
        ]
    )
    raw = str(resp.content).strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()

    try:
        decision = json.loads(raw)
    except json.JSONDecodeError:
        decision = {"tool": None, "answer": raw}

    result: dict = {"step": step, "decision": decision}
    if decision.get("tool"):
        tool = next((t for t in tools if t.name == decision["tool"]), None)
        if tool is None:
            result["error"] = f"unknown tool {decision['tool']}"
        else:
            try:
                output = await tool.ainvoke(decision.get("args", {}))
                result["output"] = str(output)
            except Exception as e:
                result["error"] = str(e)

    return {
        "tool_results": state["tool_results"] + [result],  # type: ignore[typeddict-item]
        "current_step": step_idx + 1,  # type: ignore[typeddict-item]
    }


def should_continue(state: AgentState) -> str:
    if state["current_step"] >= len(state["plan"]):
        return "synthesizer"
    return "tool_executor"


SYNTH_PROMPT = """Ты — ассистент ML-инженера. Пользователь спросил:
{question}

Ты выполнил план: {plan}

Результаты инструментов:
{results}

Напиши краткий ответ на основе результатов. По-русски, по делу."""


async def synthesizer_node(state: AgentState) -> AgentState:
    user_msg = state["messages"][0].content if state["messages"] else ""
    def _result_text(r: dict) -> str:
        return r.get("output") or r.get("error") or r.get("decision", {}).get("answer", "")

    results_text = "\n\n".join(
        f"[{i+1}] {r['step']}\n{_result_text(r)}"
        for i, r in enumerate(state["tool_results"])
    )
    llm = _llm(temperature=0.3)
    resp = await llm.ainvoke(
        [
            SystemMessage(
                content=SYNTH_PROMPT.format(
                    question=user_msg, plan=state["plan"], results=results_text
                )
            )
        ]
    )
    return {"messages": [AIMessage(content=str(resp.content))]}  # type: ignore[typeddict-item]


def build_graph(tools: list[BaseTool]):  # type: ignore[no-untyped-def]
    graph = StateGraph(AgentState)
    graph.add_node("planner", lambda s: planner_node(s, tools))
    graph.add_node("tool_executor", lambda s: tool_executor_node(s, tools))
    graph.add_node("synthesizer", synthesizer_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "tool_executor")
    graph.add_conditional_edges(
        "tool_executor",
        should_continue,
        {"tool_executor": "tool_executor", "synthesizer": "synthesizer"},
    )
    graph.add_edge("synthesizer", END)
    return graph.compile()


async def run_agent(query: str) -> AsyncIterator[dict]:
    tools = await load_tools()
    app = build_graph(tools)
    initial: AgentState = {
        "messages": [HumanMessage(content=query)],
        "plan": [],
        "tool_results": [],
        "current_step": 0,
    }

    async for event in app.astream(initial, stream_mode="updates"):
        for node_name, payload in event.items():
            if node_name == "planner" and "plan" in payload:
                yield {"type": "plan", "data": payload["plan"]}
            elif node_name == "tool_executor" and "tool_results" in payload:
                last = payload["tool_results"][-1]
                decision = last.get("decision", {})
                if decision.get("tool"):
                    yield {
                        "type": "tool_call",
                        "data": {"tool": decision["tool"], "args": decision.get("args", {})},
                    }
                yield {
                    "type": "tool_result",
                    "data": {
                        "step": last["step"],
                        "output": last.get("output"),
                        "error": last.get("error"),
                    },
                }
            elif node_name == "synthesizer" and "messages" in payload:
                msg = payload["messages"][-1]
                yield {"type": "final", "data": str(msg.content)}
