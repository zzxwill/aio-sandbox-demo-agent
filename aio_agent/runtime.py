from __future__ import annotations

import contextlib
from typing import Iterator, Optional

import httpx
from agent_sandbox import Sandbox
from agent_sandbox.types.response_file_list_result import ResponseFileListResult
from agent_sandbox.types.response_file_read_result import ResponseFileReadResult
from agent_sandbox.types.response_shell_command_result import ResponseShellCommandResult
from agent_sandbox.types.response_shell_create_session_response import ResponseShellCreateSessionResponse
from agent_sandbox.types.response import Response as SandboxResponse
from agent_sandbox.types.response_list_str import ResponseListStr
from agent_sandbox.types.response_list_tools_result import ResponseListToolsResult
from agent_sandbox.types.response_call_tool_result import ResponseCallToolResult

from .config import SandboxConfig


class SandboxRuntime:
    """
    Thin wrapper around the official SDK that preconfigures HTTP clients with the
    required `faasInstanceName` query parameter.
    """

    def __init__(self, config: SandboxConfig | None = None):
        self.config = config or SandboxConfig.from_env()
        self._httpx_client = httpx.Client(
            base_url=self.config.base_url,
            params=self.config.httpx_params,
            timeout=self.config.request_timeout,
        )
        self.client = Sandbox(base_url=self.config.base_url, httpx_client=self._httpx_client)
        self._log_prefix = "[sandbox]"

    def _log(self, message: str) -> None:
        print(f"{self._log_prefix} {message}")

    # --- Convenience helpers -------------------------------------------------

    def list_path(self, path: str = ".") -> ResponseFileListResult:
        self._log(f"API call: file.list_path(path={path})")
        return self.client.file.list_path(path=path)

    def read_file(self, path: str, start_line: Optional[int] = None, end_line: Optional[int] = None) -> ResponseFileReadResult:
        self._log(f"API call: file.read_file(file={path}, start_line={start_line}, end_line={end_line})")
        return self.client.file.read_file(file=path, start_line=start_line, end_line=end_line)

    def write_file(
        self,
        path: str,
        content: str,
        *,
        append: bool = False,
        leading_newline: bool = False,
        trailing_newline: bool = False,
    ):
        self._log(f"API call: file.write_file(file={path})")
        return self.client.file.write_file(
            file=path,
            content=content,
            append=append,
            leading_newline=leading_newline,
            trailing_newline=trailing_newline,
        )

    def exec_shell(
        self,
        command: str,
        *,
        session_id: Optional[str] = None,
        workdir: Optional[str] = None,
        async_mode: bool = False,
    ) -> ResponseShellCommandResult:
        self._log(f"API call: shell.exec_command(command={command}, workdir={workdir}, async={async_mode})")
        return self.client.shell.exec_command(
            command=command,
            id=session_id,
            exec_dir=workdir,
            async_mode=async_mode,
        )

    def create_shell_session(self, workdir: Optional[str] = None) -> ResponseShellCreateSessionResponse:
        self._log(f"API call: shell.create_session(workdir={workdir})")
        return self.client.shell.create_session(workdir=workdir)

    def list_mcp_servers(self) -> ResponseListStr:
        self._log("API call: mcp.list_mcp_servers()")
        return self.client.mcp.list_mcp_servers()

    def list_mcp_tools(self, server: str) -> ResponseListToolsResult:
        self._log(f"API call: mcp.list_mcp_tools(server={server})")
        return self.client.mcp.list_mcp_tools(server_name=server)

    def call_mcp_tool(self, server: str, tool: str, payload: dict) -> ResponseCallToolResult:
        self._log(f"MCP call: server={server}, tool={tool}, args={payload}")
        return self.client.mcp.execute_mcp_tool(server_name=server, tool_name=tool, request=payload)

    def sandbox_context(self) -> SandboxResponse:
        return self.client.sandbox.get_context()

    # --- Context-manager plumbing --------------------------------------------

    def close(self) -> None:
        if self._httpx_client:
            self._httpx_client.close()

    def __enter__(self) -> "SandboxRuntime":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def screenshot(self) -> Iterator[bytes]:
        return self.client.browser.screenshot()

    def browser_info(self) -> SandboxResponse:
        return self.client.browser.get_info()

    @contextlib.contextmanager
    def streaming_shell(self, command: str) -> Iterator[bytes]:
        with self.client.shell.with_raw_response.exec_command(command=command).response as stream:
            yield stream.iter_bytes()
