from __future__ import annotations

import json
from dataclasses import dataclass
import os
from typing import Any, Dict, List, Optional, Protocol

from .config import SandboxConfig


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: Dict[str, Any]


PLANNING_TOOLS: List[ToolSpec] = [
    ToolSpec(
        name="list_directory",
        description="List files/folders inside the sandbox. Use to gather context before editing.",
        schema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    ),
    ToolSpec(
        name="run_shell",
        description="Execute shell commands for compiling, installing deps, or running scripts.",
        schema={
            "type": "object",
            "properties": {"command": {"type": "string"}, "workdir": {"type": "string"}},
            "required": ["command"],
        },
    ),
    ToolSpec(
        name="read_file",
        description="Read file contents to analyze code or data.",
        schema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    ),
    ToolSpec(
        name="call_mcp_tool",
        description="Invoke browser or chrome_devtools MCP tools for browsing, screenshots, etc.",
        schema={
            "type": "object",
            "properties": {
                "server": {"type": "string"},
                "tool": {"type": "string"},
                "args": {"type": "object"},
            },
            "required": ["server", "tool", "args"],
        },
    ),
    ToolSpec(
        name="finish",
        description="Finish when the goal is satisfied. Provide a final_answer field.",
        schema={"type": "object", "properties": {"final_answer": {"type": "string"}}, "required": ["final_answer"]},
    ),
]


@dataclass
class PlannerResponse:
    thought: str
    action: str
    action_input: Dict[str, Any]


class Planner(Protocol):
    def plan(self, goal: str, history: List[Dict[str, Any]], tools: List[ToolSpec] = PLANNING_TOOLS) -> PlannerResponse:
        ...


class RuleBasedPlanner:
    """
    Extremely small heuristic planner so the agent can run without LLM keys.
    It first lists the workspace root and then finishes with a summary.
    """

    def plan(self, goal: str, history: List[Dict[str, Any]], tools: List[ToolSpec] = PLANNING_TOOLS) -> PlannerResponse:
        if not history:
            return PlannerResponse(
                thought="Need to inspect the sandbox workspace layout before acting.",
                action="list_directory",
                action_input={"path": "."},
            )
        return PlannerResponse(
            thought="Provide a concise answer using the gathered observations.",
            action="finish",
            action_input={
                "final_answer": f"Goal: {goal}\nObservations: {json.dumps(history[-1]['result'])}",
            },
        )


class OpenAIPlanner:
    """
    Thin wrapper around OpenAI's Chat Completions endpoint to drive tool selection.
    """

    def __init__(self, config: SandboxConfig, model: Optional[str] = None, temperature: float = 0.2):
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("openai package is required for OpenAIPlanner. Install openai>=1.0") from exc

        base_url = config.llm_base_url
        api_key = os.getenv("OPENAI_API_KEY")
        client_kwargs = {}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(**client_kwargs)
        self.model = model or config.llm_model
        self.temperature = temperature

    def plan(self, goal: str, history: List[Dict[str, Any]], tools: List[ToolSpec] = PLANNING_TOOLS) -> PlannerResponse:
        from openai import APIError  # type: ignore

        history_text = json.dumps(history, ensure_ascii=False)
        tool_text = json.dumps([tool.__dict__ for tool in tools], ensure_ascii=False)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous agent deciding which All-in-One sandbox tool to run next. "
                    "Reply with strict JSON: {\"thought\": str, \"action\": str, \"action_input\": object}."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Goal: {goal}\n"
                    f"History: {history_text}\n"
                    f"Available tools: {tool_text}\n"
                    "Pick the next action."
                ),
            },
        ]
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=messages,
            )
        except APIError as exc:  # pragma: no cover - network path
            raise RuntimeError(f"LLM planning failed: {exc}") from exc

        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
        return PlannerResponse(
            thought=data.get("thought", ""),
            action=data.get("action", "finish"),
            action_input=data.get("action_input") or {},
        )
