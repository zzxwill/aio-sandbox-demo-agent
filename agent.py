from __future__ import annotations

import argparse
import json
import os
import textwrap
import time
from dataclasses import dataclass
from pathlib import PurePosixPath
import shlex
from typing import Dict, List

import httpx

from aio_agent.config import SandboxConfig
from aio_agent.runtime import SandboxRuntime


def log(message: str) -> None:
    print(f"[agent] {message}")


class ArkChatClient:
    """Minimal wrapper around an Ark chat completion endpoint."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_id: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
    ):
        self.api_key = api_key or os.getenv("ARK_API_KEY")
        self.model_id = model_id or os.getenv("ARK_MODEL_ID")
        self.base_url = (base_url or os.getenv("ARK_API_BASE") or "").rstrip("/")
        if not self.api_key or not self.model_id:
            raise RuntimeError("ARK_API_KEY and ARK_MODEL_ID must be set before running the agent.")
        if not self.base_url:
            raise RuntimeError("ARK_API_BASE must be set (or pass base_url parameter) before running the agent.")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            timeout=timeout,
        )
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def generate_site_spec(self, user_prompt: str) -> Dict:
        system = (
            "You are an expert frontend engineer. "
            "You build self-contained static websites using plain HTML, CSS, and small amounts of vanilla JavaScript. "
            "All assets must be remote (CDN) or embedded as data URIs."
        )

        error_hint = None
        for attempt in range(1, self.max_retries + 1):
            user = self._build_user_prompt(user_prompt, error_hint)
            payload = {
                "model": self.model_id,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.1 if error_hint else 0.2,
                "stream": False,
                "response_format": {"type": "json_object"},
                "extra_body": {"enable_json_fallback": True},
            }
            try:
                response = self._client.post("/chat/completions", json=payload)
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
            except httpx.TimeoutException as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"Ark request timed out after {attempt} attempts.") from exc
                log(f"Ark request timed out (attempt {attempt}); retrying...")
                time.sleep(self.backoff_seconds * attempt)
                continue
            try:
                return self._parse_json(content)
            except RuntimeError as exc:
                error_hint = str(exc)
                if attempt >= 3:
                    raise
                log("Ark output was not valid JSON; retrying with stricter instructions...")
        raise RuntimeError("Failed to obtain valid JSON after multiple attempts.")

    @staticmethod
    def _build_user_prompt(user_prompt: str, error_hint: str | None) -> str:
        prompt = textwrap.dedent(
            f"""
            Build a single-page website for the following idea:
            \"\"\"{user_prompt}\"\"\"

            Requirements:
            - Produce semantic HTML with responsive layout and subtle animations.
            - Include consistent color palette, hero section, and at least one interactive element (e.g., tabs, accordion, cards).
            - Use only browser-native technologies; no npm-only frameworks.

            Respond ONLY with valid JSON following this schema:
            {{
              "files": [
                {{"path": "site/index.html", "content": "<!doctype html>..."}},
                {{"path": "site/styles.css", "content": "body {{ ... }}"}},
                {{"path": "site/script.js", "content": "document.addEventListener(..."}}
              ],
              "notes": "optional build hints"
            }}
            - Paths must start with "site/".
            - Ensure index.html links to styles.css and script.js (if script exists).
            - Do NOT include markdown, comments outside JSON, or backticks.
            """
        ).strip()
        if error_hint:
            prompt += textwrap.dedent(
                f"""

                IMPORTANT:
                - Previous response was invalid JSON ({error_hint}).
                - Output must be a single JSON object with double-escaped strings.
                - Do NOT include markdown fences, explanations, or trailing characters.
                """
            )
        return prompt

    @staticmethod
    def _parse_json(content: str) -> Dict:
        attempts = []

        def try_parse(data: str, label: str):
            try:
                return json.loads(data)
            except json.JSONDecodeError as exc:
                attempts.append(f"{label}: {exc}")
                return None

        result = try_parse(content, "raw")
        if result is not None:
            return result

        if "```" in content:
            fenced = content.split("```", 2)[1]
            fenced = fenced.replace("json", "", 1).strip()
            result = try_parse(fenced, "fenced")
            if result is not None:
                return result

        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = content[start : end + 1]
            result = try_parse(snippet, "trimmed")
            if result is not None:
                return result

        preview = content[:1000]
        if len(content) > 1000:
            preview += "..."
        raise RuntimeError(
            "Failed to parse Ark response as JSON.\n"
            f"Attempts: {' | '.join(attempts)}\n"
            f"Raw response preview:\n{preview}"
        )


@dataclass
class WebsiteBuildResult:
    project_dir: str
    dist_dir: str
    server_session: str
    preview_url: str


class WebsiteBuilderAgent:
    def __init__(self, runtime: SandboxRuntime, llm: ArkChatClient, base_dir: str = "/tmp/ark_site"):
        self.runtime = runtime
        self.llm = llm
        self.project_dir = base_dir.rstrip("/")
        self.dist_dir = f"{self.project_dir}/dist"
        self.server_port = 4173

    def run(self, prompt: str) -> WebsiteBuildResult:
        log("Requesting site specification from Ark model...")
        spec = self.llm.generate_site_spec(prompt)
        files = spec.get("files", [])
        if not files:
            raise RuntimeError("LLM response did not include any files.")
        log(f"Received {len(files)} file(s) from LLM.")

        self._reset_workspace()
        self._write_files(files)
        self._build_dist()
        session_id = self._start_server()
        preview_url = f"http://127.0.0.1:{self.server_port}"
        self._preview_in_browser(preview_url)
        return WebsiteBuildResult(
            project_dir=self.project_dir,
            dist_dir=self.dist_dir,
            server_session=session_id,
            preview_url=preview_url,
        )

    def _reset_workspace(self) -> None:
        log(f"Resetting workspace at {self.project_dir}...")
        self.runtime.exec_shell(f"rm -rf {shlex.quote(self.project_dir)}")
        self.runtime.exec_shell(f"mkdir -p {shlex.quote(self.project_dir)}")

    def _write_files(self, files: List[Dict[str, str]]) -> None:
        for file in files:
            rel_path = file.get("path")
            content = file.get("content")
            if not rel_path or content is None:
                continue
            rel_posix = str(PurePosixPath(rel_path).as_posix()).lstrip("/")
            if not rel_posix.startswith("site/"):
                rel_posix = f"site/{rel_posix}"
            abs_path = f"{self.project_dir}/{rel_posix}"
            parent = os.path.dirname(abs_path)
            log(f"Writing {abs_path}...")
            self.runtime.exec_shell(f"mkdir -p {shlex.quote(parent)}")
            self.runtime.write_file(path=abs_path, content=content)

    def _build_dist(self) -> None:
        log("Copying site/ -> dist/ ...")
        python_code = textwrap.dedent(
            f"""
            import os, shutil
            src = "{self.project_dir}/site"
            dst = "{self.dist_dir}"
            if not os.path.exists(src):
                raise SystemExit("site directory missing")
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print("Copied site to", dst)
            """
        ).strip()
        self.runtime.exec_shell(f"python3 -c {shlex.quote(python_code)}")

    def _start_server(self) -> str:
        log("Starting HTTP server...")
        command = f"python3 -m http.server {self.server_port}"
        result = self.runtime.exec_shell(command, workdir=self.dist_dir, async_mode=True)
        session_id = ""
        if result.data and getattr(result.data, "session_id", None):
            session_id = result.data.session_id
        time.sleep(2)
        return session_id

    def _preview_in_browser(self, url: str) -> None:
        log(f"Opening {url} in sandbox browser and taking screenshot...")
        self.runtime.call_mcp_tool("browser", "browser_navigate", {"url": url})
        self.runtime.call_mcp_tool("browser", "browser_vision_screen_capture", {})


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and preview a website via the All-in-One sandbox.")
    parser.add_argument("prompt", help="High-level description of the website to build.")
    parser.add_argument(
        "--sandbox-endpoint",
        help="Full sandbox endpoint, e.g. https://...volceapi.com?faasInstanceName=...",
    )
    args = parser.parse_args()

    if args.sandbox_endpoint:
        config = SandboxConfig.from_endpoint(args.sandbox_endpoint)
    else:
        config = SandboxConfig.from_env()
    llm = ArkChatClient()
    with SandboxRuntime(config) as runtime:
        agent = WebsiteBuilderAgent(runtime=runtime, llm=llm)
        result = agent.run(args.prompt)
        print(
            json.dumps(
                {
                    "project_dir": result.project_dir,
                    "dist_dir": result.dist_dir,
                    "server_session": result.server_session,
                    "preview_url": result.preview_url,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
