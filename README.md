## All-in-One Sandbox Agent Scaffold

This repo now bundles a lightweight Python scaffold that talks directly to the 火山 veFaaS All-in-One Sandbox via both the REST API and the exposed MCP servers, so you can plug any LLM planner on top of the browser/terminal/file primitives.

### Layout

- `src/aio_agent/` – reusable building blocks:
  - `config.py` – environment-driven configuration.
  - `runtime.py` – wraps the official `agent-sandbox` SDK with the required `faasInstanceName` query param baked in.
  - `planner.py` – action planner abstractions (`RuleBasedPlanner` + optional `OpenAIPlanner`).
  - `agent.py` – simple ReAct-style loop that repeatedly lets the planner choose a tool and feeds back the observation.
  - `run_demo.py` – sample entrypoint showing direct API calls + the rule-based agent loop.
- `requirements.txt` – pip dependencies (`agent-sandbox`, `httpx`, optional `openai`).

### Prerequisites

1. **Python 3.9+**
2. **Sandbox endpoint** – you **must** provide either:

   ```bash
   export AIO_SANDBOX_BASE_URL="https://<your-apigateway-host>"
   export AIO_SANDBOX_INSTANCE="<your-faasInstanceName>"
   ```

   *(leave `/v1` off the base URL; the SDK adds it automatically)*

   or a single gateway URL that already contains the query parameter:

   ```bash
   export AIO_SANDBOX_ENDPOINT="https://<host>?faasInstanceName=<instance>"
   ```

   Without one of these inputs the code will abort with a helpful error.

3. *(Optional)* **LLM key** – set `OPENAI_API_KEY` (or edit `planner.py` to wire in another provider) if you want the `OpenAIPlanner` instead of the default rule-based stub.

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The SDK requires `agent-sandbox==0.0.10`; installing through `requirements.txt` ensures matching types.

### Quick Demo

```bash
python -m src.aio_agent.run_demo
```

The script:

1. Lists the sandbox root via `/v1/file/list`.
2. Runs `pwd` via `/v1/shell/exec_command`.
3. Enumerates MCP servers (`/v1/mcp/servers`).
4. Runs the `AioSandboxAgent` with the heuristic planner so you can see the event loop structure.

Sample output (truncated):

```
[sandbox] root listing response:
{
  "success": true,
  "data": {
    "path": ".",
    "files": [...]
  }
}
[agent] run_result:
{
  "status": "completed",
  "final_answer": "Goal: Inspect..."
}
```

### Writing Custom Agents

1. Instantiate `SandboxRuntime` once and pass it to `AioSandboxAgent` (or use it directly for bespoke workflows).
2. Implement your own `Planner` (see `planner.py`) that looks at `history` and returns `PlannerResponse(thought, action, action_input)`. Supported actions right now:
   - `list_directory`
   - `read_file`
   - `run_shell`
   - `call_mcp_tool`
   - `finish`
3. Feed the agent a textual goal and iterate. Results are JSON-serializable so you can store traces or relay them back to an outer orchestrator.

### Using MCP Tools Directly

`SandboxRuntime` exposes `list_mcp_servers`, `list_mcp_tools(server)`, and `call_mcp_tool(server, tool, payload)` helpers, all of which go through `/v1/mcp`. You can therefore:

```python
runtime = SandboxRuntime()
tools = runtime.list_mcp_tools("browser")
result = runtime.call_mcp_tool(
    server="browser",
    tool="navigate_and_extract",
    payload={"url": "https://www.lixiang.com"}
)
```

Swap `"browser"` for `"chrome_devtools"` when you need DOM-level control or screenshotting via MCP.

### Website Builder Agent

The root-level `agent.py` script turns a natural-language prompt into a fully hosted static site:

```bash
export ARK_API_KEY=your_ark_api_key
export ARK_MODEL_ID=your_model_id # e.g. deepseek-v3-250324 or any other Ark-compatible model
export ARK_API_BASE=https://ark.cn-beijing.volces.com/api/v3 # or your custom Ark API endpoint
# supply either the base+instance pair...
export AIO_SANDBOX_BASE_URL="https://<your-apigateway-host>"
export AIO_SANDBOX_INSTANCE="<your-faasInstanceName>"
# ...or a single endpoint
# export AIO_SANDBOX_ENDPOINT="https://<host>?faasInstanceName=<instance>"
python3 agent.py --sandbox-endpoint "https://<host>?faasInstanceName=<instance>" "Colorful landing page for an AI gardening assistant"
```

What it does:

- Calls the Ark chat endpoint you configured (JSON-only responses enforced) to generate `site/index.html`, `site/styles.css`, and other assets.
- Uploads those files into the sandbox (`/tmp/ark_site`) via the REST file API, runs a Python-based “build” step that mirrors everything into `/tmp/ark_site/dist`, and launches `python3 -m http.server 4173` from that directory.
- Uses the sandbox’s `browser` MCP server to open `http://127.0.0.1:4173` and capture a screenshot so you can immediately inspect the result. The script prints the project directory, dist folder, running shell session ID, and preview URL as JSON.

This keeps the workflow minimal—no npm install or framework scaffolding—while still meeting the requirements of “generate → build → run → preview” entirely inside the All-in-One sandbox.

### Next Steps

1. Replace `RuleBasedPlanner` with `OpenAIPlanner` (or implement a Claude/Qwen planner) for fully autonomous behavior.
2. Extend `AioSandboxAgent._execute` with more tools (`write_file`, `browser.execute_action`, `sandbox.code.execute_python`, etc.).
3. Persist agent traces and surface them in your own UI, or wrap this package inside an MCP server so upstream orchestrators (OpenAI o1, Claude computer-use) can reuse it.
