from __future__ import annotations

import json

from .agent import AioSandboxAgent
from .config import SandboxConfig
from .runtime import SandboxRuntime


def pretty(data):
    return json.dumps(data, indent=2, ensure_ascii=False)


def main() -> None:
    config = SandboxConfig.from_env()
    print(f"Using sandbox: {config.base_url} (instance={config.faas_instance_name})")

    with SandboxRuntime(config) as runtime:
        listing = runtime.list_path(".")
        print("[sandbox] root listing response:")
        print(pretty(listing.model_dump()))

        shell = runtime.exec_shell("pwd")
        print("[sandbox] pwd output:")
        print(pretty(shell.model_dump()))

        servers = runtime.list_mcp_servers()
        print("[sandbox] MCP servers:")
        print(pretty(servers.model_dump()))

    agent = AioSandboxAgent(config=config)
    result = agent.run("Inspect the sandbox root and describe its contents.", max_steps=2)
    print("[agent] run_result:")
    print(pretty(result))
    agent.close()


if __name__ == "__main__":
    main()
