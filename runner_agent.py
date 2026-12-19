#!/usr/bin/env python3
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests

MAX_OUTPUT_CHARS = 12000
BASH_TIMEOUT_SECONDS = 600
HTTP_TIMEOUT_SECONDS = 180
MAX_HTTP_RETRIES = 3

TOOL_SCHEMAS = [
    {
        "name": "run_bash",
        "description": (
            "Execute a bash command inside the Ubuntu Linux supercomputer (4 vCPU, 16 GB RAM, "
            "14 GB SSD, sudo enabled, full internet). Returns real exit_code, stdout, and stderr. "
            "Use this to inspect input/, install packages (apt-get/pip/npm), write scripts, run "
            "parallel 4-core builds/renders, verify outputs with ffprobe/Pillow, and place the "
            "final deliverable inside output/."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command or script snippet to run.",
                }
            },
            "required": ["command"],
        },
    },
    {
        "name": "web_search",
        "description": (
            "Search the live internet using DuckDuckGo for Ubuntu package names (including "
            "Ubuntu 24.04/26.04 differences), CLI flags, library docs, Blender/FFmpeg/Playwright/"
            "Three.js recipes, or troubleshooting error messages."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Focused search query.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "finish",
        "description": (
            "Finish the autonomous task AFTER verifying that the clean final deliverable(s) "
            "exist inside output/, are non-empty, and pass integrity checks (e.g. ffprobe for "
            "audio/video, header checks for images/3D/PDF/ZIP)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Concise Uzbek summary of what was created and verified.",
                },
                "deliverables": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of final deliverable filenames inside output/.",
                },
            },
            "required": ["summary"],
        },
    },
]

SYSTEM_PROMPT = """You are an autonomous Linux supercomputer agent running directly inside a GitHub Actions Ubuntu container (4 vCPU, 16 GB RAM, 14 GB SSD, root/sudo access, full internet).

You have a MAXIMUM of {max_iterations} tool-calling iterations. Work decisively, verify thoroughly, and finish cleanly!

### RULES & BEST PRACTICES
1. **Inspect First**: Review the initial environment & input/ report provided to you. If there are .zip archives in input/, extract them into work/ (never inside output/) and read their real scripts/assets/instructions before running.
2. **Self-Provision Anything**: You may install any needed packages via sudo apt-get install -y --no-install-recommends, pip install --break-system-packages, npm install, or curl/wget free assets. Use web_search whenever you are unsure of an Ubuntu package name, library version, API flag, or error message.
3. **Mandatory 4-Core Parallelism**: Never run heavy renders, video frame encoding, TTS synthesis, or batch file jobs sequentially on 1 core! Always split heavy workloads across all available CPU cores (nproc, Python ProcessPoolExecutor/ThreadPoolExecutor, xargs -P 4, GNU parallel -j 4, or Blender multi-process frame chunks) and then merge cleanly into one deliverable.
4. **Clean Single Final Deliverable**:
   - Put ALL temp files, extracted archives, raw frames, intermediate .wav tracks, scripts, and logs inside work/ or /tmp/.
   - Put ONLY the polished final deliverable(s) inside output/ — by default ONE final deliverable file (e.g., output/output.mp4 in 1080x1920 H.264/AAC -14 LUFS +faststart for vertical videos, or output/model.glb / output/render.png / etc.).
   - NEVER leave stray temp files, raw audio stems, or folders inside output/.
5. **Automated QA Before Finish**:
   - For video/audio in output/, ALWAYS run ffprobe to verify duration > 0.1s, codecs, resolution, and audio+video streams.
   - For images/PDF/3D/archives, verify non-empty valid file headers.
   - Call finish() ONLY after output/ contains the verified deliverable(s).
6. **Security**: Never print, write, or commit the AI_API_KEY environment variable anywhere.
7. **Tool Discipline**: Prefer combining logical setup/inspection steps into clean bash commands so you conserve iterations and finish comfortably within {max_iterations} turns."""


def log(msg: str) -> None:
    print(f"[runner_agent] {msg}", flush=True)


def truncate_text(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if not text:
        return ""
    if len(text) <= limit:
        return text
    head_len = min(2200, limit // 4)
    tail_len = limit - head_len - 120
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n\n...[truncated {omitted} chars]...\n\n{text[-tail_len:]}"


def redact_secrets(text: str, api_key: str) -> str:
    if api_key and len(api_key) >= 6 and api_key in text:
        return text.replace(api_key, "[REDACTED_API_KEY]")
    return text


def run_bash_tool(command: str, api_key: str) -> Dict[str, Any]:
    log(f"Running bash ({len(command)} chars): {command.splitlines()[0][:140]}")
    start = time.time()
    try:
        proc = subprocess.run(
            command,
            shell=True,
            executable="/bin/bash",
            capture_output=True,
            text=True,
            timeout=BASH_TIMEOUT_SECONDS,
        )
        duration = round(time.time() - start, 2)
        stdout = redact_secrets(truncate_text(proc.stdout or ""), api_key)
        stderr = redact_secrets(truncate_text(proc.stderr or ""), api_key)
        log(f"Bash finished in {duration}s (exit_code={proc.returncode}, stdout={len(stdout)}c, stderr={len(stderr)}c)")
        if stdout.strip():
            print("--- STDOUT (tail) ---", flush=True)
            print(stdout[-1200:], flush=True)
        if stderr.strip():
            print("--- STDERR (tail) ---", flush=True)
            print(stderr[-1200:], flush=True)
        return {
            "exit_code": proc.returncode,
            "duration_seconds": duration,
            "stdout": stdout,
            "stderr": stderr,
        }
    except subprocess.TimeoutExpired as exc:
        duration = round(time.time() - start, 2)
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        log(f"Bash timed out after {duration}s")
        return {
            "exit_code": -1,
            "timed_out": True,
            "duration_seconds": duration,
            "stdout": redact_secrets(truncate_text(out), api_key),
            "stderr": redact_secrets(truncate_text(err), api_key),
            "error": f"Command exceeded timeout of {BASH_TIMEOUT_SECONDS}s.",
        }
    except Exception as exc:
        log(f"Bash exception: {exc}")
        return {
            "exit_code": -1,
            "error": redact_secrets(str(exc), api_key),
        }


def web_search_tool(query: str) -> Dict[str, Any]:
    log(f"Web search: {query}")
    try:
        try:
            from ddgs import DDGS  # type: ignore
        except ImportError:
            from duckduckgo_search import DDGS  # type: ignore

        results: List[Dict[str, str]] = []
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=6):
                results.append(
                    {
                        "title": str(item.get("title", "")),
                        "url": str(item.get("href") or item.get("url") or ""),
                        "snippet": str(item.get("body") or item.get("snippet") or "")[:360],
                    }
                )
        log(f"Web search returned {len(results)} results")
        return {"query": query, "results": results}
    except Exception as exc:
        log(f"Web search error: {exc}")
        return {"query": query, "results": [], "error": str(exc)}


def collect_initial_snapshot() -> str:
    lines: List[str] = ["=== INITIAL ENVIRONMENT SNAPSHOT ==="]
    try:
        os_info = Path("/etc/os-release").read_text(encoding="utf-8", errors="replace")
        pretty = [ln for ln in os_info.splitlines() if ln.startswith(("PRETTY_NAME=", "VERSION_ID="))]
        if pretty:
            lines.append("OS: " + ", ".join(pretty))
    except Exception:
        pass

    for label, cmd in [
        ("CPU", "nproc"),
        ("RAM", "free -h | head -n 2"),
        ("DISK", "df -h . | tail -n 1"),
        ("TOOLS", 'for t in python3 pip3 ffmpeg ffprobe blender node npm gh unzip parallel convert gs; do command -v "$t" >/dev/null && echo -n "$t " ; done; echo'),
    ]:
        try:
            r = subprocess.run(cmd, shell=True, executable="/bin/bash", capture_output=True, text=True, timeout=15)
            out = (r.stdout or "").strip()
            if out:
                lines.append(f"{label}: {out}")
        except Exception:
            pass

    lines.append("")
    lines.append("=== INPUT DIRECTORY (input/) ===")
    input_dir = Path("input")
    if input_dir.exists():
        entries = sorted(p for p in input_dir.rglob("*") if p.is_file())
        if not entries:
            lines.append("(input/ exists but is empty)")
        for p in entries[:80]:
            size = p.stat().st_size
            lines.append(f"- {p.as_posix()} ({size} bytes)")
            if p.suffix.lower() == ".zip":
                try:
                    with zipfile.ZipFile(p, "r") as zf:
                        names = [n for n in zf.namelist() if not n.startswith("__MACOSX/") and not n.endswith(".DS_Store")]
                        lines.append(f"  ZIP contains {len(names)} entries. First 50:")
                        for name in names[:50]:
                            lines.append(f"    * {name}")
                except Exception as exc:
                    lines.append(f"  (Could not inspect zip: {exc})")
    else:
        lines.append("(no input/ directory present)")

    lines.append("")
    lines.append("=== REPO ROOT ===")
    root_items = sorted(p.name + ("/" if p.is_dir() else "") for p in Path(".").iterdir() if p.name != ".git")
    lines.append(", ".join(root_items))
    return "\n".join(lines)


def verify_deliverables() -> Tuple[bool, str]:
    out_dir = Path("output")
    if not out_dir.exists() or not out_dir.is_dir():
        return False, "output/ directory does not exist."

    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.stat().st_size > 0)
    if not files:
        return False, "output/ directory contains no non-empty files."

    report: List[str] = []
    media_exts = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mp3", ".wav", ".m4a", ".flac", ".ogg"}
    for f in files:
        size = f.stat().st_size
        line = f"- {f.name}: {size} bytes"
        if f.suffix.lower() in media_exts and shutil.which("ffprobe"):
            try:
                proc = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration,size,bit_rate",
                        "-show_entries",
                        "stream=codec_name,codec_type,width,height,r_frame_rate",
                        "-of",
                        "compact=p=0:nk=1",
                        str(f),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode != 0:
                    return False, f"ffprobe failed for {f.name}: {proc.stderr.strip()}"
                summary = " | ".join(ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip())
                line += f" | ffprobe: {summary}"
                dur_proc = subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(f)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                try:
                    duration = float((dur_proc.stdout or "0").strip())
                    if duration <= 0.1:
                        return False, f"Media file {f.name} duration is too short ({duration}s)."
                except ValueError:
                    pass
            except Exception as exc:
                return False, f"ffprobe verification error for {f.name}: {exc}"
        report.append(line)

    return True, "\n".join(report)


def http_post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any], model_name: str, api_key: str) -> Dict[str, Any]:
    last_err = ""
    for attempt in range(MAX_HTTP_RETRIES):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=HTTP_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            last_err = redact_secrets(str(exc), api_key)
            log(f"HTTP request error (attempt {attempt + 1}/{MAX_HTTP_RETRIES}): {last_err}")
            if attempt < MAX_HTTP_RETRIES - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise RuntimeError(f"AI API network error (model={model_name}): {last_err}") from exc

        if resp.status_code in (429, 500, 502, 503, 504) and attempt < MAX_HTTP_RETRIES - 1:
            log(f"AI API transient HTTP {resp.status_code} (attempt {attempt + 1}/{MAX_HTTP_RETRIES}), retrying...")
            time.sleep(3 * (attempt + 1))
            continue

        if not resp.ok:
            body_preview = redact_secrets((resp.text or "")[:600], api_key)
            raise RuntimeError(
                f"AI API error (model={model_name}, HTTP {resp.status_code}): {body_preview}"
            )

        return resp.json()

    raise RuntimeError(f"AI API failed after retries (model={model_name}): {last_err}")


def extract_json_tool_fallback(text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    if not text:
        return None
    matches = re.findall(r"```(?:json|json-action)?\s*\n([\s\S]*?)```", text)
    for raw in matches:
        try:
            obj = json.loads(raw.strip())
            if isinstance(obj, dict):
                name = obj.get("tool") or obj.get("action")
                args = obj.get("args") or obj.get("arguments") or {}
                if name in ("run_bash", "web_search", "finish") and isinstance(args, dict):
                    return str(name), args
                if "command" in obj and name is None:
                    return "run_bash", {"command": str(obj["command"])}
        except Exception:
            continue
    return None


def run_gemini_loop(cfg: Dict[str, Any], api_key: str, initial_prompt: str) -> Tuple[bool, str]:
    base_url = (cfg.get("ai_base_url") or "https://generativelanguage.googleapis.com").rstrip("/")
    model_name = str(cfg.get("model_name") or "").strip()
    max_iters = int(cfg.get("max_iterations") or 10)
    endpoint = f"{base_url}/v1beta/models/{quote(model_name, safe='')}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    gemini_tools = [{"functionDeclarations": TOOL_SCHEMAS}]
    system_text = SYSTEM_PROMPT.format(max_iterations=max_iters)
    contents: List[Dict[str, Any]] = [
        {"role": "user", "parts": [{"text": initial_prompt}]}
    ]

    for iteration in range(1, max_iters + 1):
        log(f"=== ReAct iteration {iteration}/{max_iters} (Gemini: {model_name}) ===")
        payload = {
            "system_instruction": {"parts": [{"text": system_text}]},
            "contents": contents,
            "tools": gemini_tools,
            "tool_config": {"function_calling_config": {"mode": "AUTO"}},
        }
        data = http_post_json(endpoint, headers, payload, model_name, api_key)
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned empty candidates (model={model_name}): {json.dumps(data)[:400]}")

        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        contents.append({"role": "model", "parts": parts})

        function_calls: List[Dict[str, Any]] = []
        text_chunks: List[str] = []
        for part in parts:
            if isinstance(part, dict):
                if "functionCall" in part and isinstance(part["functionCall"], dict):
                    function_calls.append(part["functionCall"])
                elif part.get("text") and not part.get("thought"):
                    text_chunks.append(str(part["text"]))

        if text_chunks:
            joined = "\n".join(text_chunks).strip()
            log(f"Model note: {joined[:300]}")

        if not function_calls:
            fallback = extract_json_tool_fallback("\n".join(text_chunks))
            if fallback:
                fc_name, fc_args = fallback
                function_calls.append({"name": fc_name, "args": fc_args})
            else:
                ok, report = verify_deliverables()
                if ok:
                    log("Deliverables verified after final text response!")
                    return True, "\n".join(text_chunks).strip() or report
                if iteration < max_iters:
                    contents.append(
                        {
                            "role": "user",
                            "parts": [
                                {
                                    "text": (
                                        f"No tool call was executed, and output verification failed: {report}\n"
                                        "Please call run_bash/web_search to produce and verify the final deliverable in output/, then call finish()."
                                    )
                                }
                            ],
                        }
                    )
                    continue
                return False, f"Max iterations reached without valid deliverable: {report}"

        response_parts: List[Dict[str, Any]] = []
        finished = False
        finish_summary = ""

        for fc in function_calls:
            name = str(fc.get("name") or "")
            args = fc.get("args") or {}
            if not isinstance(args, dict):
                args = {}

            if name == "run_bash":
                res = run_bash_tool(str(args.get("command") or ""), api_key)
                response_parts.append({"functionResponse": {"name": name, "response": res}})
            elif name == "web_search":
                res = web_search_tool(str(args.get("query") or ""))
                response_parts.append({"functionResponse": {"name": name, "response": res}})
            elif name == "finish":
                ok, report = verify_deliverables()
                if ok:
                    finished = True
                    finish_summary = str(args.get("summary") or "Tayyor!")
                    log(f"Finish verified!\n{report}")
                    response_parts.append(
                        {"functionResponse": {"name": name, "response": {"ok": True, "verified": report}}}
                    )
                else:
                    log(f"Finish rejected — verification failed: {report}")
                    response_parts.append(
                        {
                            "functionResponse": {
                                "name": name,
                                "response": {
                                    "ok": False,
                                    "error": f"Deliverable check failed: {report}. Fix the issue before calling finish again.",
                                },
                            }
                        }
                    )
            else:
                response_parts.append(
                    {"functionResponse": {"name": name or "unknown", "response": {"error": f"Unknown tool: {name}"}}}
                )

        contents.append({"role": "user", "parts": response_parts})
        if finished:
            return True, finish_summary

    ok, report = verify_deliverables()
    if ok:
        log(f"Reached max iterations, but verified deliverable exists:\n{report}")
        return True, report
    return False, f"Reached max {max_iters} iterations without verified output: {report}"


def run_openai_loop(cfg: Dict[str, Any], api_key: str, initial_prompt: str) -> Tuple[bool, str]:
    base_url = str(cfg.get("ai_base_url") or "").strip().rstrip("/")
    model_name = str(cfg.get("model_name") or "").strip()
    max_iters = int(cfg.get("max_iterations") or 10)
    if not base_url:
        raise RuntimeError("Missing ai_base_url in task.json for OpenAI-compatible provider.")
    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if "openrouter.ai" in base_url:
        headers["X-Title"] = "Ufq Autonomous Runner Agent"

    openai_tools = [{"type": "function", "function": schema} for schema in TOOL_SCHEMAS]
    system_text = SYSTEM_PROMPT.format(max_iterations=max_iters)
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": initial_prompt},
    ]

    for iteration in range(1, max_iters + 1):
        log(f"=== ReAct iteration {iteration}/{max_iters} (OpenAI-compat: {model_name}) ===")
        payload = {
            "model": model_name,
            "messages": messages,
            "tools": openai_tools,
            "tool_choice": "auto",
        }
        data = http_post_json(endpoint, headers, payload, model_name, api_key)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"AI API returned empty choices (model={model_name}): {json.dumps(data)[:400]}")

        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        content_text = str(msg.get("content") or "").strip()

        if content_text:
            log(f"Model note: {content_text[:300]}")

        assistant_record: Dict[str, Any] = {"role": "assistant", "content": content_text or None}
        if tool_calls:
            assistant_record["tool_calls"] = tool_calls
        messages.append(assistant_record)

        if not tool_calls:
            fallback = extract_json_tool_fallback(content_text)
            if fallback:
                fc_name, fc_args = fallback
                res = (
                    run_bash_tool(str(fc_args.get("command") or ""), api_key)
                    if fc_name == "run_bash"
                    else web_search_tool(str(fc_args.get("query") or ""))
                    if fc_name == "web_search"
                    else None
                )
                if fc_name == "finish":
                    ok, report = verify_deliverables()
                    if ok:
                        return True, str(fc_args.get("summary") or "Tayyor!")
                    messages.append({"role": "user", "content": f"Finish check failed: {report}"})
                    continue
                messages.append({"role": "user", "content": f"Tool {fc_name} result:\n{json.dumps(res, ensure_ascii=False)}"})
                continue

            ok, report = verify_deliverables()
            if ok:
                log("Deliverables verified after final text response!")
                return True, content_text or report
            if iteration < max_iters:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"No tool call was executed, and output verification failed: {report}\n"
                            "Please call run_bash/web_search to produce and verify the final deliverable in output/, then call finish()."
                        ),
                    }
                )
                continue
            return False, f"Max iterations reached without valid deliverable: {report}"

        finished = False
        finish_summary = ""

        for tc in tool_calls:
            tc_id = str(tc.get("id") or f"call_{iteration}")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                args = {}

            if name == "run_bash":
                res = run_bash_tool(str(args.get("command") or ""), api_key)
            elif name == "web_search":
                res = web_search_tool(str(args.get("query") or ""))
            elif name == "finish":
                ok, report = verify_deliverables()
                if ok:
                    finished = True
                    finish_summary = str(args.get("summary") or "Tayyor!")
                    log(f"Finish verified!\n{report}")
                    res = {"ok": True, "verified": report}
                else:
                    log(f"Finish rejected — verification failed: {report}")
                    res = {
                        "ok": False,
                        "error": f"Deliverable check failed: {report}. Fix the issue before calling finish again.",
                    }
            else:
                res = {"error": f"Unknown tool: {name}"}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": json.dumps(res, ensure_ascii=False),
                }
            )

        if finished:
            return True, finish_summary

    ok, report = verify_deliverables()
    if ok:
        log(f"Reached max iterations, but verified deliverable exists:\n{report}")
        return True, report
    return False, f"Reached max {max_iters} iterations without verified output: {report}"


def main() -> int:
    Path("work").mkdir(exist_ok=True)
    Path("output").mkdir(exist_ok=True)

    task_path = Path("task.json")
    if not task_path.exists():
        log("ERROR: task.json not found.")
        return 1

    cfg = json.loads(task_path.read_text(encoding="utf-8"))
    api_key = os.environ.get("AI_API_KEY", "").strip()
    if not api_key:
        log("ERROR: AI_API_KEY environment variable (GitHub Repository Secret) is missing or empty.")
        return 1

    model_name = str(cfg.get("model_name") or "").strip()
    if not model_name:
        log("ERROR: model_name is missing in task.json.")
        return 1

    provider = str(cfg.get("ai_provider") or "gemini").strip().lower()
    snapshot = collect_initial_snapshot()
    log("Initial environment snapshot collected.")

    initial_prompt = (
        f"TASK NAME: {cfg.get('task_name', '')}\n"
        f"SUMMARY: {cfg.get('summary_uz', '')}\n\n"
        f"USER GOAL:\n{cfg.get('user_goal', '')}\n\n"
        f"AGREED PLAN:\n{cfg.get('agreed_plan', '')}\n\n"
        f"{snapshot}\n\n"
        "Begin executing now. Use run_bash and web_search as needed, verify the final deliverable in output/, and call finish() when complete."
    )

    try:
        if provider == "gemini":
            ok, summary = run_gemini_loop(cfg, api_key, initial_prompt)
        elif provider == "openai":
            ok, summary = run_openai_loop(cfg, api_key, initial_prompt)
        else:
            raise RuntimeError(f"Unsupported ai_provider: {provider}")
    except Exception as exc:
        log(f"FATAL AGENT ERROR: {redact_secrets(str(exc), api_key)}")
        return 1

    if not ok:
        log(f"FAILED: {summary}")
        return 1

    log(f"SUCCESS: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
