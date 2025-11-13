from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from .config import SandboxConfig
from .planner import Planner, PlannerResponse, RuleBasedPlanner
from .runtime import SandboxRuntime


def _model_to_dict(model: Any) -> Any:
    """
    Convert pydantic responses to vanilla Python structures.
    """
    if hasattr(model, "model_dump"):
        return model.model_dump()
    if hasattr(model, "dict"):
        return model.dict()
    return model


@dataclass
class AgentObservation:
    action: str
    params: Dict[str, Any]
    result: Dict[str, Any]


class UnsupportedActionError(RuntimeError):
    """Raised when the planner emits an unknown action."""


class AioSandboxAgent:
    def __init__(
        self,
        *,
        runtime: Optional[SandboxRuntime] = None,
        planner: Optional[Planner] = None,
        config: Optional[SandboxConfig] = None,
    ):
        self.config = config or SandboxConfig.from_env()
        self.runtime = runtime or SandboxRuntime(self.config)
        self.planner = planner or RuleBasedPlanner()

    def close(self) -> None:
        self.runtime.close()

    def run(self, goal: str, max_steps: int = 5) -> Dict[str, Any]:
        """
        Main control loop. At each step ask the planner for the next tool invocation,
        execute it, then feed the observation back.
        """
        history: List[Dict[str, Any]] = []
        for step in range(1, max_steps + 1):
            plan = self.planner.plan(goal, history)
            observation = self._execute(plan)
            history.append(
                {
                    "step": step,
                    "thought": plan.thought,
                    "action": plan.action,
                    "action_input": plan.action_input,
                    "result": observation,
                }
            )
            if plan.action == "finish":
                return {"status": "completed", "history": history, "final_answer": observation.get("final_answer")}
        return {"status": "incomplete", "history": history, "final_answer": None}

    # --------------------------------------------------------------------- #
    # Tool execution helpers
    # --------------------------------------------------------------------- #

    def _execute(self, plan: PlannerResponse) -> Dict[str, Any]:
        action = plan.action
        params = plan.action_input

        if action == "list_directory":
            path = params.get("path", ".")
            result = self.runtime.list_path(path=path)
            return {"type": "list_directory", "path": path, "data": _model_to_dict(result)}

        if action == "read_file":
            path = params.get("path")
            if not path:
                raise ValueError("read_file requires a 'path' parameter")
            result = self.runtime.read_file(path)
            return {"type": "read_file", "path": path, "data": _model_to_dict(result)}

        if action == "run_shell":
            command = params.get("command")
            if not command:
                raise ValueError("run_shell requires a 'command' parameter")
            workdir = params.get("workdir")
            result = self.runtime.exec_shell(command, workdir=workdir)
            data = _model_to_dict(result)
            return {"type": "run_shell", "command": command, "data": data}

        if action == "call_mcp_tool":
            server = params.get("server")
            tool = params.get("tool")
            args = params.get("args", {})
            if not (server and tool):
                raise ValueError("call_mcp_tool requires 'server' and 'tool'")
            result = self.runtime.call_mcp_tool(server=server, tool=tool, payload=args)
            return {
                "type": "call_mcp_tool",
                "server": server,
                "tool": tool,
                "args": args,
                "data": _model_to_dict(result),
            }

        if action == "finish":
            return {"final_answer": params.get("final_answer", "")}

        raise UnsupportedActionError(f"Planner requested unknown action '{action}'")
