"""One-shot Monty programs with host-scheduled asynchronous tool calls."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .base import EventEmittingTool, ToolInvocationContext, ToolInvocationRejected, ToolResult
from .engine.contracts import PreparedTools, ToolDefinitionView
from .engine.nested import (
    FILE_BODY_FIELDS, SHORTCUTS, ChildReply, ChildToolScope, available_shortcuts, child_argument_summary,
)

if TYPE_CHECKING:
    from pydantic_monty import AsyncMontySession


MAX_CALLS = 50
_MAX_SLEEP_SECONDS = 10
MAX_OUTPUT_BYTES = 32 * 1024
_NOTICE_BYTES = 256
_HEAD_BYTES = (MAX_OUTPUT_BYTES - _NOTICE_BYTES) * 2 // 5
_TAIL_BYTES = MAX_OUTPUT_BYTES - _HEAD_BYTES


@dataclass(frozen=True)
class _RunCodeDefinition(ToolDefinitionView):
    """Request-only documentation. Keep the original contract for admission checks."""

    shortcuts: tuple[str, ...] = ()
    help_text: str = ""

    @property
    def parameters(self) -> dict[str, Any]:
        params = super().parameters
        code = params["properties"]["code"]
        code["description"] = self.help_text + code["description"]
        return params

    def to_schema(self) -> dict[str, Any]:
        return {**super().to_schema(), "input_schema": self.parameters}

    def to_openai_schema(self) -> dict[str, Any]:
        schema = super().to_openai_schema()
        schema["function"]["parameters"] = self.parameters
        return schema


def _signature(name: str, schema: dict[str, Any]) -> str:
    spec = SHORTCUTS[name]
    args = [spec.first] if spec.first else []
    required = schema.get("required", [])
    props = schema.get("properties", {})
    keywords = [key for key in required if key != spec.first]
    optional = [key for key in props if key != spec.first and key not in required and key.isidentifier()]
    if name == "read_file":
        optional = [key for key in ("offset", "limit") if key in optional]
    elif name == "query_jsonl":
        optional = [key for key in ("fields", "where", "limit") if key in optional]
    if name not in {"write_file", "bash"}:
        optional = optional[:3]
    keywords.extend(f"{key}=?" for key in optional)
    if name in {"read_file", "glob"}:
        keywords.append("with_meta=False")
    if keywords:
        args.extend(["*", *keywords])
    result = {
        "text": "str", "paths": "list[str]", "json": "JSON or str", "search": "JSON or str",
        "bash": "dict or filtered str",
    }[spec.result]
    if name == "read_file":
        result = "str or dict (with_meta=True)"
    elif name == "glob":
        result = "list[str] or dict (with_meta=True)"
    return f"await tools.{name}({', '.join(args)}) -> {result}"


def describe_run_code(prepared: PreparedTools) -> PreparedTools:
    """Share a frozen inventory between the model schema and the Monty module."""
    target = prepared.targets.get("run_code")
    if type(target) is not RunCodeTool:
        return prepared
    names = available_shortcuts(prepared)
    views = {view.name: view for view in prepared.definitions}
    views.update(prepared.routed_definitions)
    lines = [
        "All tools.* calls are async. Always await them. Use print() for output.",
        "For independent searches, page fetches or file reads, import asyncio and use "
        "await asyncio.gather(...) instead of awaiting each item in a loop. "
        "Do not pass return_exceptions. Catch errors inside each coroutine.",
    ]
    example = next((key for key in ("web_extract", "web_search", "read_file") if key in names), None)
    if "web_search" in names and "web_extract" in names:
        lines.extend([
            "import asyncio",
            "async def fetch(url):",
            "    try: return url, (await tools.web_extract(url))[:240]",
            "    except RuntimeError as e: return url, str(e)[:120]",
            "async def research(query):",
            "    try: data = await tools.web_search(query)",
            "    except RuntimeError as e: return str(e)[:120]",
            "    if not isinstance(data, dict): return str(data)[:120]",
            "    hits = data.get('Result', {}).get('WebResults', [])",
            "    urls = [hit['Url'] for hit in hits if hit.get('Url')][:3]",
            "    return await asyncio.gather(*(fetch(u) for u in urls)) if urls else []",
            "queries = ['solar capacity 2025', 'wind production 2025']",
            "results = await asyncio.gather(*(research(q) for q in queries))",
            "for q, pages in zip(queries, results): print(q, pages)",
            "",
        ])
    elif example:
        inputs = {
            "web_extract": "['https://example.com/a', 'https://example.com/b']",
            "web_search": "['solar capacity 2025', 'wind production 2025']",
            "read_file": "['a.md', 'b.md', 'c.md']",
        }
        lines.extend([
            "import asyncio",
            "async def fetch(item):",
            f"    try: return await tools.{example}(item)",
            "    except (FileNotFoundError, RuntimeError) as e: return str(e)",
            f"items = {inputs[example]}",
            "results = await asyncio.gather(*(fetch(item) for item in items))",
            "for item, result in zip(items, results): print(item, str(result)[:120])",
            "",
        ])
    if "read_file" in names:
        lines.extend([
            "Read up to 256 KiB of plain text without line numbers by default. Single-page JSON:",
            "import json",
            "print(len(json.loads(await tools.read_file('items.json'))['items']))",
            "",
        ])
    lines.append("Available shortcuts (common options shown, ? means optional):")
    lines.extend(_signature(name, views[name].parameters) for name in names)
    if not names:
        lines.append("None.")
    if "read_file" in names:
        lines.extend([
            "For long files use with_meta=True for a dict with text, has_more, next_offset and "
            "next_byte_offset. Continue with offset or byte_offset before parsing. "
            "If a hook replaces the page, has_more is None and text is the filtered result.",
        ])
    if FILE_BODY_FIELDS.keys() & set(names):
        lines.append("File writes run serially. Pass content and replacements by keyword.")
    if "write_file" in names or "append_file" in names:
        lines.append(r'For long text use content="\n".join(lines).')
    if "edit_file" in names:
        lines.append("Read before editing. Match old_str exactly, including whitespace.")
    if any(SHORTCUTS[name].state_write for name in names):
        lines.append("State updates run serially. Do not replay completed updates.")
    if "memory_write" in names:
        lines.append(views["memory_write"].description)
    if "bash" in names:
        lines.append(
            "Bash runs serially. Check stdout, stderr and exit_code (including nonzero exits). "
            "Foreground commands stop with the script. Only run_in_background=True starts a managed job "
            "and returns bash_id, status and lifetime."
        )
    if "glob" in names:
        lines.append("glob returns bounded paths. Use with_meta=True for paths and truncated.")
    if "web_search" in names:
        lines.append('web_search: for dicts, data["Result"]["WebResults"] is a list of items with Url, Title, Snippet.')
    if "read_video" in names or "inspect_images" in names:
        lines.append("Images/video require instruction= and use proxy analysis.")
    if "validate_table" in names:
        lines.append("Tables are input-only. A partial parse raises RuntimeError. Check data_valid on completed scans.")
    if "call_tool" in prepared.targets:
        lines.append(
            "For MCP use tool_search outside run_code first. On the next step replace the example "
            "ref and arguments with the exact returned ref and schema. Returns JSON objects/lists or text.\n"
            "result = await tools.call('RETURNED_REF', {'query': 'example'})\nprint(str(result)[:200])"
        )
    view = replace(_RunCodeDefinition.from_tool(target), shortcuts=names, help_text="\n".join(lines) + "\n")
    return replace(prepared, definitions=tuple(view if d.name == "run_code" else d for d in prepared.definitions))


def _strip_code_fence(code: str) -> str:
    """Accept a single fenced program without extracting code from surrounding prose."""
    lines = code.strip().splitlines(keepends=True)
    if len(lines) >= 3:
        start = lines[0].rstrip().lower()
        if (start in {"```", "```python", "```py", "~~~", "~~~python", "~~~py"}
                and lines[-1] == start[:3]
                and not any(line.strip().startswith(("```", "~~~")) for line in lines[1:-1])):
            return "".join(lines[1:-1])
    return code


def _host_error(name: str, args: tuple[Any, ...]) -> str:
    if name in {"open", "Path.read_text", "Path.read_bytes"}:
        return "DIRECT_FILE_ACCESS: Use await tools.read_file(path) for plain text."
    if name == "Path.iterdir":
        return "DIRECT_FILE_ACCESS: Directory listing is blocked. Use await tools.glob(pattern) only if offered."
    if name == "import" and args and isinstance(args[0], str):
        module = args[0][:64]
        hint = {
            "subprocess": "Use await tools.bash(command) only if offered. Do not retry denied commands.",
            "glob": "Use await tools.glob(pattern) only if offered.",
            "xml": "Use await tools.read_file(path) for text inspection only. XML validation needs a parser.",
            "difflib": "Compare the lines returned by await tools.read_file(path) with Python built-ins.",
        }.get(module, "Use Python built-ins or an available tool. json and re are supported.")
        return f"UNSUPPORTED_IMPORT: {module!r} is unavailable. {hint}"
    if name == "dir":
        return "UNSUPPORTED_OPERATION: dir() is unavailable. Check offered tools or use tool_search outside run_code."
    if name.startswith(("Path.", "os.")):
        return f"UNSUPPORTED_OPERATION: {name[:64]} is blocked. Use an available tool for external access."
    return "Unsupported host operation in run_code. Use an available tool for external access."


@dataclass
class _ChildProgress:
    calls: list[dict[str, Any]] = field(default_factory=list)
    file_changes: list[dict[str, Any]] = field(default_factory=list)
    head: bytearray = field(default_factory=bytearray)
    tail: bytearray = field(default_factory=bytearray)
    output_bytes: int = 0
    calls_before_truncation: int | None = None

    def collect(self, stream: str, text: str) -> None:
        # Bound temporary encodings too, even for a single very large print.
        for start in range(0, len(text), MAX_OUTPUT_BYTES):
            data = text[start:start + MAX_OUTPUT_BYTES].encode("utf-8")
            self.output_bytes += len(data)
            if self.output_bytes > MAX_OUTPUT_BYTES and self.calls_before_truncation is None:
                self.calls_before_truncation = len(self.calls)
            take = min(len(data), _HEAD_BYTES - len(self.head))
            self.head.extend(data[:take])
            self.tail.extend(data[take:][-_TAIL_BYTES:])
            if len(self.tail) > _TAIL_BYTES:
                del self.tail[:-_TAIL_BYTES]

    def render(self, *, completed: bool) -> str:
        if self.calls_before_truncation is None:
            # The head/tail boundary can split a UTF-8 code point.
            return (self.head + self.tail).decode("utf-8")
        # Leave room for the notice and marker inside the same 32 KiB budget.
        head = self.head.decode("utf-8", errors="ignore")
        tail = self.tail[_NOTICE_BYTES:].decode("utf-8", errors="ignore")
        retained = len(head.encode()) + len(tail.encode())
        status = "Script completed. " if completed else ""
        return (
            f"{status}Output truncated: {retained} of {self.output_bytes} bytes shown. "
            "Do not repeat completed actions to recover output.\n"
            f"{head}\n... {self.output_bytes - retained} bytes omitted ...\n{tail}"
        )

    def receipt(self) -> dict[str, Any]:
        receipt: dict[str, Any] = {
            "child_calls": len(self.calls),
            "successful_child_calls": sum(c["status"] == "ok" for c in self.calls),
            "calls": self.calls,
        }
        if self.file_changes:
            receipt.update(file_changes_version=2, file_changes=self.file_changes)
        if self.calls_before_truncation is not None:
            receipt.update(output_truncated=True, output_bytes=self.output_bytes,
                           child_calls_before_truncation=self.calls_before_truncation)
        return receipt

    def failure(self, message: str, *, keep_output: bool = False) -> ToolResult:
        receipt = self.receipt()
        status = f"Child calls confirmed successful: {receipt['successful_child_calls']} of {len(self.calls)} attempted."
        if self.calls:
            status += " No rollback. Do not replay completed actions or retry denied calls.\n"
            status += ", ".join(f"{i} {c['name']} {c['status']}" for i, c in enumerate(self.calls, 1))
        writes = [
            f"{i} {call['name']}" + (" " + ", ".join(map(repr, call["paths"])) if call.get("paths") else "")
            for i, call in enumerate(self.calls, 1) if call.get("write_completed")
        ]
        error = f"{message}\n{status}"
        jobs = [c["bash_id"] for c in self.calls if "bash_id" in c]
        if jobs:
            error = f"Background Bash started (bash_id): {', '.join(jobs)}.\n{error}"
        if writes:
            error = f"Completed writes before failure: {', '.join(writes)}.\n{error}"
        # Failed tool messages use the post-hook error channel. Never put guest output
        # in raw_output, which bypasses result-text filtering.
        pending = any(c["status"] == "unconfirmed" for c in self.calls)
        if keep_output and self.output_bytes and not pending:
            error += f"\nPartial output (incomplete):\n{self.render(completed=False)}"
        elif self.calls_before_truncation is not None:
            error += "\nOutput truncated and withheld."
        return ToolResult(success=False, error=error, raw_output=receipt)


def _child_value(result: ToolResult, with_meta: bool, name: str) -> Any:
    value = result.content
    if not isinstance(result, ChildReply):
        return value
    if with_meta:
        if name == "glob":
            if result.page is None:
                return {"paths": None, "truncated": None, "text": value}
            return {"paths": result.program_data, **result.page}
        return {"text": value, **(result.page or {"has_more": None, "next_offset": None, "next_byte_offset": None})}
    if result.program_data is not None:
        return result.program_data
    if result.result_kind == "paths":
        return [] if value == "No files found." else value.splitlines()
    if result.result_kind == "json" or (
        result.result_kind in {"search", "mcp"} and value.lstrip().startswith(("{", "["))
    ):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass  # A hook can replace structured data with filtered text.
    return value


def monty_binary() -> Path | None:
    """Only run the worker shipped by the installed extra, never a PATH lookup."""
    if sys.version_info < (3, 11):
        return None
    try:
        runtime = metadata.distribution("pydantic-monty-runtime")
        if not (runtime.version == metadata.version("pydantic-monty-client")
                == metadata.version("pydantic-monty")):
            return None
    except metadata.PackageNotFoundError:
        return None
    name = "monty.exe" if os.name == "nt" else "monty"
    for entry in runtime.files or ():
        if entry.name == name:
            binary = Path(entry.locate()).resolve()
            if binary.is_file() and os.access(binary, os.X_OK):
                return binary
    return None


def _check_arguments(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    if len(json.dumps([args, kwargs], allow_nan=False, ensure_ascii=False).encode()) > 64 * 1024:
        raise OverflowError("Child arguments exceed 64 KiB")


def _request(
    name: str, args: tuple[Any, ...], kwargs: dict[str, Any], refs: Mapping[str, str],
) -> tuple[str, dict[str, Any]]:
    if name == "call":
        if len(args) != 2 or kwargs or not isinstance(args[0], str) or not isinstance(args[1], dict):
            raise ValueError("Use await tools.call(tool_ref, arguments_dict)")
        summary = child_argument_summary(refs.get(args[0], ""), args[1])
        _check_arguments((args[0], summary), kwargs)
        return "call_tool", {"tool_ref": args[0], "arguments_json": json.dumps(args[1], allow_nan=False)}
    key = SHORTCUTS[name].first
    if key is None and args:
        raise ValueError(f"tools.{name} takes no positional arguments")
    if len(args) > 1 or (args and key in kwargs):
        raise ValueError(f"tools.{name} accepts only {key} positionally")
    if name not in FILE_BODY_FIELDS:
        _check_arguments(args, kwargs)
    if args:
        kwargs[key] = args[0]
    if name in FILE_BODY_FIELDS:
        # Normalize positional patches before excluding the natively limited body.
        _check_arguments((), child_argument_summary(name, kwargs))
    return name, kwargs


class _ChildStopped(Exception):
    """A host rejection must never be injected into guest Python."""

    def __init__(self, message: str, permission_request: dict | None = None):
        super().__init__(message)
        self.permission_request = permission_request


_AWAIT_HINT = "Missing await: use await tools.name(...) or await asyncio.gather(...)."
_Dispatch = Callable[[str, dict[str, Any]], Awaitable[ToolResult]]

# Monty can settle *all* external futures when only one was awaited. Wrap the
# preloaded shortcuts in guest coroutines so an unused call never reaches the
# host. Count created vs started coroutines for diagnostics, not admission.
_ASYNC_TOOLS = """
import tools
class _Tools: pass
_shortcuts = _Tools()
_unawaited_tools = []
def _async_tool(fn):
    def call(*args, **kwargs):
        _unawaited_tools.append(None)
        async def invoke():
            _unawaited_tools.pop()
            return await fn(*args, **kwargs)
        return invoke()
    return call
"""


async def _dispatch_child(
    dispatch: _Dispatch, tool: str, args: dict[str, Any], with_meta: bool,
    record: dict[str, Any], index: int,
) -> dict[str, Any]:
    try:
        result = await dispatch(tool, args)
    except ToolInvocationRejected as exc:
        result = exc.to_result()
    if not result.success:
        record["status"] = "failed"
        if isinstance(result, ChildReply) and result.result_kind == "bash":
            # Preserve the native failed receipt even when the script handles the exit code.
            return {"return_value": result.program_data}
        if isinstance(result, ChildReply) and result.error_kind == "business":
            missing = result.result_kind == "missing_file"
            if missing:
                record["status"] = "missing"
            exception = FileNotFoundError if missing else RuntimeError
            return {"exception": exception((result.error or tool)[:2048])}
        message = f"Child {index} ({record['name']}): {result.error}"[:2048]
        if (result.error or "").startswith("CHILD_TOOL_UNAVAILABLE:"):
            message += " Changing arguments cannot enable this tool. Use an available alternative."
        raise _ChildStopped(message, result.permission_request)
    record["status"] = "ok"
    if isinstance(result, ChildReply) and result.write_completed:
        record["write_completed"] = True
        if result.write_paths:
            record["paths"] = result.write_paths
    if isinstance(result, ChildReply) and result.result_kind == "bash" and result.program_data:
        if bash_id := result.program_data.get("bash_id"):
            record["bash_id"] = bash_id
    if isinstance(result, ChildReply) and result.page:
        if result.page.get("has_more") or result.page.get("truncated"):
            record["truncated"] = True
    return {"return_value": _child_value(result, with_meta, tool)}


class RunCodeTool(EventEmittingTool):
    """The guest can request calls, but never receives a host object or callback."""

    name = "run_code"
    cancel_on_agent_cancel = True
    description = (
        "Use one restricted Python program to batch tool calls, compare files, calculate "
        "totals or filter large results before they enter the conversation. Await every tool. "
        "Use one tool's result in the next call and print only the findings or totals. "
        "Prefer direct tools for a single lookup or full output. "
        "All external access goes through available tools. Never retry denied commands. See code for examples."
    )
    parameters = {
        "type": "object",
        "properties": {
            "description": {"type": "string", "default": "", "description": "Optional purpose of this program"},
            "code": {
                "type": "string", "minLength": 1, "maxLength": 8000,
                "description": (
                    "Use try/except (FileNotFoundError, RuntimeError) per item to skip missing files, "
                    "invalid arguments, duplicate queries, failed pages or MCP tool errors. "
                    "Report verification challenges and skip them. "
                    "No open(), pathlib I/O, os.listdir(), subprocess or direct network or shell access. "
                    f"Use json, re or time.sleep ({_MAX_SLEEP_SECONDS} seconds total). "
                    "xml, lxml, PIL, glob and difflib are unavailable. "
                    "Use only the listed shortcuts. JSON tools can return filtered text. "
                    "Each run starts fresh. Up to 50 calls share the task budget. "
                    "Printed output is clipped at 32 KiB. Only send authorized data to external tools. "
                    "Calls use the same approvals as direct tools. Approval resumes the pending call. No rollback. "
                    "Never retry denied actions or replay completed actions after an error."
                ),
            },
            "timeout": {"type": "integer", "minimum": 1, "default": 60, "description": "Seconds, capped at 120."},
        },
        "required": ["code"],
        "additionalProperties": False,
    }

    async def execute(self, **kwargs: Any) -> ToolResult:
        return await self.invoke(kwargs)

    async def _invoke_validated(
        self, arguments: dict[str, Any], *, context: ToolInvocationContext | None,
    ) -> ToolResult:
        binary = monty_binary()
        if binary is None:
            return ToolResult(success=False, error="run_code requires the run-code extra on Python 3.11+")
        import pydantic_monty as monty

        timeout = min(arguments.get("timeout", 60), 120)
        progress = _ChildProgress()
        try:
            async with asyncio.timeout(timeout) as timer:
                if context and isinstance(context.invoke_child_tool, ChildToolScope):
                    context.invoke_child_tool.script_timeout = timer
                    progress.file_changes = context.invoke_child_tool.file_changes
                return await self._run(binary, _strip_code_fence(arguments["code"]), timeout, context, progress)
        except asyncio.TimeoutError:
            return progress.failure("run_code timed out", keep_output=True)
        except (monty.MontyError, ValueError, TypeError, RecursionError, OverflowError) as exc:
            if isinstance(exc, monty.MontyRuntimeError):
                cause = exc.exception()
                if isinstance(cause, AttributeError) and "'_Tools' object has no attribute" in str(exc):
                    return progress.failure(f"CHILD_TOOL_UNAVAILABLE: {str(exc)[:256]}. "
                                            "Changing arguments cannot enable this tool. Check available shortcuts.")
                if isinstance(cause, (AttributeError, TypeError)) and "'coroutine'" in str(exc):
                    return progress.failure(f"{_AWAIT_HINT} {str(exc)[:256]}")
            return progress.failure(f"run_code: {str(exc)[:1024]}", keep_output=True)

    async def _run(
        self, binary: Path, code: str, timeout: int, context: ToolInvocationContext | None,
        progress: _ChildProgress,
    ) -> ToolResult:
        import pydantic_monty as monty

        # Use the exact snapshot shown to the model. Admission is still rechecked
        # by the host on each call, including after hooks and tool replacement.
        dispatch = context.invoke_child_tool if context else None
        if isinstance(dispatch, ChildToolScope):
            definition = next(d for d in dispatch.prepared.definitions if d.name == self.name)
            names = set(definition.shortcuts) if isinstance(definition, _RunCodeDefinition) else set()
            if "call_tool" in dispatch.prepared.targets:
                names.add("call")
        else:
            # A standalone invocation has no ambient tool access.
            names = {*SHORTCUTS, "call"} if dispatch else set()
        allowed_functions = {f"tools.{key}" for key in names}
        module = monty.ExternalModule({key: lambda: None for key in names})
        limits = {
            "max_memory": 32 * 1024 * 1024, "max_feed_duration_secs": timeout,
            # A call can suspend once on dispatch and once on await.
            "max_total_sleep_secs": _MAX_SLEEP_SECONDS, "max_suspensions": 2 * MAX_CALLS + 8,
        }
        async with monty.AsyncMonty(binary_path=binary, max_processes=1) as pool:
            async with pool.checkout(limits=limits, external_modules={"tools": module}) as session:
                bindings = "".join(f"_shortcuts.{key} = _async_tool(tools.{key})\n" for key in sorted(names))
                await session.feed_run(_ASYNC_TOOLS + bindings + "tools = _shortcuts")
                try:
                    async with asyncio.TaskGroup() as group:
                        return await self._drive(session, code, progress, dispatch, allowed_functions, group)
                except ExceptionGroup as errors:
                    # TaskGroup cancels and joins siblings before reporting a fatal child.
                    error = errors.exceptions[0]
                    if isinstance(error, _ChildStopped):
                        failure = progress.failure(str(error))
                        # Hosts without a negotiator emit the normal legacy request event.
                        failure.permission_request = error.permission_request
                        return failure
                    raise error from None

    async def _drive(
        self, session: AsyncMontySession, code: str, progress: _ChildProgress, dispatch: _Dispatch | None,
        allowed_functions: set[str], group: asyncio.TaskGroup,
    ) -> ToolResult:
        import pydantic_monty as monty

        refs = dispatch.prepared.route_refs if isinstance(dispatch, ChildToolScope) else {}
        pending: dict[int, asyncio.Task[dict[str, Any]]] = {}
        try:
            state = await session.feed_start(code + "\n_unawaited_tools != []", print_callback=progress.collect)
            while True:
                if isinstance(state, monty.MontyComplete):
                    if pending or state.output:
                        return progress.failure(_AWAIT_HINT)
                    return ToolResult(success=True, content=progress.render(completed=True),
                                      raw_output=progress.receipt())
                if isinstance(state, monty.AsyncFutureSnapshot):
                    ids = state.pending_call_ids
                    # TaskGroup owns cancellation. A second cancel from gather can
                    # interrupt the scheduler while it is joining a child tool.
                    answers = await asyncio.gather(
                        *(asyncio.shield(pending[i]) for i in ids), return_exceptions=True,
                    )
                    settled = {}
                    for call_id, answer in zip(ids, answers):
                        del pending[call_id]
                        if isinstance(answer, BaseException):
                            raise answer
                        settled[call_id] = answer
                    state = await state.resume(settled)
                    continue
                if not isinstance(state, monty.AsyncFunctionSnapshot):
                    return progress.failure("Unsupported host operation in run_code")
                if state.is_os_function and state.function_name == "system.sleep":
                    await asyncio.sleep(state.args[0])
                    state = await state.resume({"return_value": None})
                    continue
                if state.is_os_function or state.function_name not in allowed_functions:
                    return progress.failure(_host_error(state.function_name, state.args))
                if dispatch is None:
                    return progress.failure("Child tools require an active engine step")
                if len(progress.calls) >= MAX_CALLS:
                    return progress.failure("run_code child call limit reached", keep_output=True)
                name = state.function_name.removeprefix("tools.")
                try:
                    tool, args = _request(name, state.args, state.kwargs, refs)
                    with_meta = name in {"read_file", "glob"} and args.pop("with_meta", False)
                    if not isinstance(with_meta, bool):
                        raise ValueError(f"{name} with_meta must be a boolean")
                except (TypeError, ValueError) as exc:
                    progress.calls.append({"name": name, "status": "failed"})
                    state = await state.resume({"exception": RuntimeError(f"INVALID_TOOL_ARGUMENTS: {exc}")})
                    continue
                label = refs.get(args["tool_ref"], name) if name == "call" else name
                record = {"name": label, "status": "unconfirmed"}
                progress.calls.append(record)
                pending[state.call_id] = group.create_task(
                    _dispatch_child(dispatch, tool, args, with_meta, record, len(progress.calls))
                )
                # A plain return_value here would give the guest a non-awaitable.
                state = await state.resume({"future": ...})
        finally:
            for task in pending.values():
                if not task.done() and not task.cancelling():
                    task.cancel()
