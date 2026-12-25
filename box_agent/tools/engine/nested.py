"""Host-only admission, scheduling and result boundary for run_code calls."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, NamedTuple
from uuid import uuid4

from ...desktop_memory.tools import DesktopMemoryTool
from ...events import ArtifactEvent
from ...mcp_servers.web_extract import WebExtractTool
from ...schema import FunctionCall, ToolCall
from ..base import Tool, ToolInvocationRejected, ToolResult
from ..bash_tool import BashKillTool, BashOutputTool, BashTool
from ..file.apply_patch_tool import ApplyPatchTool
from ..file.email_tool import ReadEmailTool
from ..file.jsonl_tool import JsonlQueryTool
from ..file.read_tool import MissingFileResult, ReadTool, _program_read_window
from ..file.validate_table_tool import ValidateTableTool
from ..file_tools import AppendTool, EditTool, SearchFilesTool, WriteTool
from ..image_inspection_tool import ImageInspectionTool
from ..jupyter_tool import SandboxStatusTool
from ..local_tool_exposure import WORKSPACE_MUTATING_TOOLS
from ..mcp_bootstrap import is_default_hosted_search_url
from ..mcp_loader import MCPTool, _public_mcp_tool_name
from ..memory_tool import (
    ExternalMemoryReadTool, ExternalMemorySearchTool, MemoryListCorrectionsTool,
    MemoryReadTool, MemorySearchTool,
)
from ..ripgrep_tool import GlobTool, GrepTool
from ..skill_catalog_tool import ListSkillsTool
from ..todo_tool import TodoReadTool
from ..video_tool import ReadVideoTool
from .call_contracts import ToolCallRecord
from .contracts import PreparedTools


FILE_BODY_FIELDS = {
    "write_file": ("content",), "append_file": ("content",),
    "edit_file": ("old_str", "new_str"), "apply_patch": ("patch",),
}


def child_argument_summary(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Leave generated file bodies to the native validators, outside diagnostics."""
    fields = FILE_BODY_FIELDS.get(name)
    if not fields:
        return arguments
    return {
        key: f"<{len(value)} chars>" if key in fields and isinstance(value, str) else value
        for key, value in arguments.items()
    }


class Shortcut(NamedTuple):
    first: str | None
    targets: tuple[type[Tool], ...]
    result: str = "text"


# The guest API, help text and host admission all use the same definitions.
SHORTCUTS = {
    "read_file": Shortcut("path", (ReadTool,)),
    "write_file": Shortcut("path", (WriteTool,)),
    "edit_file": Shortcut("path", (EditTool,)),
    "append_file": Shortcut("path", (AppendTool,)),
    "apply_patch": Shortcut("patch", (ApplyPatchTool,)),
    "query_jsonl": Shortcut("path", (JsonlQueryTool,), "json"),
    "glob": Shortcut("pattern", (GlobTool,), "paths"),
    "grep": Shortcut("pattern", (GrepTool,)),
    "search_files": Shortcut("pattern", (SearchFilesTool,)),
    "read_email": Shortcut("path", (ReadEmailTool,), "json"),
    "validate_table": Shortcut("path", (ValidateTableTool,), "json"),
    "web_search": Shortcut("query", (MCPTool,), "search"),
    "web_extract": Shortcut("url", (MCPTool, WebExtractTool)),
    "inspect_images": Shortcut("image_paths", (ImageInspectionTool,)),
    "read_video": Shortcut("path", (ReadVideoTool,), "json"),
    "list_skills": Shortcut("query", (ListSkillsTool,), "json"),
    "todo_read": Shortcut("todo_id", (TodoReadTool,)),
    "goal_read": Shortcut(None, ()),  # The owning Agent loads tools during startup.
    "sandbox_status": Shortcut(None, (SandboxStatusTool,)),
    "bash": Shortcut("command", (BashTool,), "bash"),
    "bash_output": Shortcut("bash_id", (BashOutputTool,)),
    "bash_kill": Shortcut("bash_id", (BashKillTool,)),
    "memory_read": Shortcut("path", (MemoryReadTool, ExternalMemoryReadTool)),
    "memory_search": Shortcut("query", (MemorySearchTool, ExternalMemorySearchTool, DesktopMemoryTool)),
    "memory_list_corrections": Shortcut("status", (MemoryListCorrectionsTool,)),
    "memory_managed_read": Shortcut("entry_ref", (DesktopMemoryTool,), "json"),
    "memory_experience_search": Shortcut("query", (DesktopMemoryTool,), "json"),
}

_PARALLEL_READS = frozenset({
    "read_file", "search_files", "glob", "grep", "query_jsonl", "read_email",
    "validate_table", "list_skills", "todo_read", "goal_read",
    "sandbox_status", "memory_read", "memory_search", "memory_list_corrections",
    "memory_managed_read", "memory_experience_search", "web_search", "web_extract",
})


def trusted_target(call: ToolCallRecord) -> bool:
    name, target = call.name, call.target
    if target is None or target.name != name:
        return False
    if name not in SHORTCUTS:
        # Only the engine's reference resolver can produce a routed MCP call.
        # A name, a local tool_ref or a registered but undiscovered tool cannot.
        return call.requested_name == "call_tool" and call.routed and call.tool_id is not None
    return _trusted_shortcut(name, target)


def _trusted_shortcut(name: str, target: Tool) -> bool:
    if name == "goal_read":
        from ...agent import _GoalReadTool

        return type(target) is _GoalReadTool
    if type(target) not in SHORTCUTS[name].targets:
        return False
    if type(target) is MCPTool:
        # Reuse the loader's first-party namespace exceptions. A connector or
        # custom endpoint with an identical remote name is not a shortcut.
        public = _public_mcp_tool_name(target.server_name, target.remote_name, target._connector_id)
        if public != name:
            return False
        if name == "web_search":
            return is_default_hosted_search_url(target._server_url)
        return not target._server_url
    return True


def available_shortcuts(prepared: PreparedTools) -> tuple[str, ...]:
    """Only advertise trusted targets offered or acknowledged for this step."""
    names = []
    for name in SHORTCUTS:
        target = prepared.targets.get(name)
        if target is None:
            target = prepared.routed_targets.get(name)
            if target is None or prepared.validate_routed_call(name):
                continue
        elif (prepared.route_visible is not None and not prepared.route_visible(name)) or prepared.validate_call(name):
            continue
        if target.name == name and _trusted_shortcut(name, target):
            names.append(name)
    return tuple(names)


@dataclass(slots=True)
class ChildToolScope:
    """One program's approved inventory and dispatch through the parent engine."""

    parent_id: str
    prepared: PreparedTools
    dispatch: Callable[[ChildToolScope, str, dict[str, Any]], Awaitable[ToolResult]]
    slots: asyncio.Semaphore
    search_slots: asyncio.Semaphore
    web_results: list[dict[str, Any]]
    artifacts: dict[str, ArtifactEvent] = field(default_factory=dict)
    file_changes: list[dict[str, Any]] = field(default_factory=list)
    audit: asyncio.Lock = field(default_factory=asyncio.Lock)
    _approval: asyncio.Lock = field(default_factory=asyncio.Lock)
    _admission: asyncio.Lock = field(default_factory=asyncio.Lock)
    _readers: set[asyncio.Task[Any]] = field(default_factory=set)
    script_timeout: asyncio.Timeout | None = None

    @asynccontextmanager
    async def approval_wait(self) -> AsyncIterator[None]:
        """One prompt at a time owns the shared timer, without blocking sibling commits."""
        async with self._approval:
            timer = self.script_timeout
            deadline = timer.when() if timer is not None else None
            if timer is None or deadline is None or timer.expired():
                yield
                return
            loop = asyncio.get_running_loop()
            remaining = deadline - loop.time()
            timer.reschedule(None)
            try:
                yield
            finally:
                timer.reschedule(loop.time() + remaining)

    @asynccontextmanager
    async def schedule(self, call: ToolCallRecord, start: AsyncIterator[Any]) -> AsyncIterator[None]:
        """Order admissions and exclusive calls, leaving only tool I/O concurrent."""
        async with self._admission:
            # Admission is ordered. Sibling result hooks do not need this lock.
            async for _ in start:
                pass  # Only the parent emits public events.
            if not call.allowed:
                # Deliver a rejection immediately, even while earlier calls are running.
                yield
                return
            if not call.parallel:
                if self._readers:
                    await asyncio.wait(self._readers)
                yield
                return
            task = asyncio.current_task()
            assert task is not None
            self._readers.add(task)
        try:
            search = self.search_slots if call.name == "web_search" else nullcontext()
            async with search, self.slots:
                yield
        finally:
            self._readers.remove(task)

    async def __call__(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name != "read_file":
            return await self.dispatch(self, name, arguments)
        token = _program_read_window.set(None)
        try:
            return await self.dispatch(self, name, arguments)
        finally:
            _program_read_window.reset(token)

    def prepare(self, name: str, arguments: dict[str, Any]) -> ToolCallRecord:
        request = ToolCall(
            id=f"child-{uuid4().hex}", type="function",
            function=FunctionCall(name=name, arguments=arguments),
        )
        prepared = self.prepared
        resolved, routed, error = prepared.resolve_call(request)
        actual = resolved.function.name
        # Deferred shortcuts must already have an acknowledged descriptor.
        if not routed and name in SHORTCUTS and name not in prepared.targets and name in prepared.routed_targets:
            routed = True
            error = prepared.validate_routed_call(name)
        target = (prepared.routed_targets if routed else prepared.targets).get(actual)
        call = ToolCallRecord(
            request.id, name, actual, resolved.function.arguments, target,
            *prepared.target_identity(actual), routed=routed, parent_tool_call_id=self.parent_id,
        )
        if error or not trusted_target(call):
            raise ToolInvocationRejected(
                "CHILD_TOOL_UNAVAILABLE", error or f"{actual} is not available to run_code",
            )
        # Only classify shortcuts after the target and hosted namespace checks.
        exclusive = actual in WORKSPACE_MUTATING_TOOLS or actual in {"bash_output", "bash_kill"}
        call.parallel = not exclusive and (actual in _PARALLEL_READS or getattr(target, "parallel_safe", False))
        args = call.arguments
        if name == "read_file" and actual == "read_file":
            _program_read_window.set((call.call_id, 256 * 1024))
        if actual in {"inspect_images", "read_video"}:
            if args.setdefault("strategy", "proxy") != "proxy":
                raise ToolInvocationRejected("NATIVE_MEDIA", f"Use {actual} directly for native attachments.")
        if actual == "validate_table" and args.setdefault("source_mode", "input") != "input":
            raise ToolInvocationRejected("INPUT_ONLY", "Use validate_table directly for file operations.")
        return call


class ChildReply(ToolResult):
    """Host-selected conversion of the final, filtered text for the guest."""

    result_kind: str
    write_completed: bool = False
    write_paths: list[str] | None = None
    page: dict[str, Any] | None = None


def _read_page(result: ToolResult, content: str) -> ChildReply:
    """Pass the reader's bounded page, never parse presentation text."""
    data = result.program_data
    if data is None:
        return ChildReply(success=True, content=content, result_kind="text")
    page = {key: data[key] for key in ("has_more", "next_offset", "next_byte_offset")}
    if "warning" in data:
        page["warning"] = data["warning"]
    return ChildReply(success=True, content=data["text"], result_kind="text", page=page)


def _ordinary_failure(call: ToolCallRecord, result: ToolResult) -> bool:
    """Classify a failed execution only after the host has admitted the call."""
    if result.error_kind == "business":
        return True
    if call.name == "bash":
        # Pre-launch denials can have no permission_request. Actual process
        # exits have a separate structured channel in child_reply.
        return False
    if call.name == "web_extract":
        # URL policy rejections share the MCP error channel. Only tagged page
        # failures from the managed extractor are recoverable.
        return False
    # Some readers return a plain ToolResult on a non-escalatable
    # denial, without permission_request or an engine policy decision.
    detail = (result.error or "").casefold()
    if any(marker in detail for marker in (
        "access denied", "permission denied", "operation not permitted", "path validation error:",
        "cannot read device file:", "cannot read windows device path:",
        "broad_home_search_blocked:", "searching git metadata (.git)",
    )):
        return False
    if isinstance(call.target, MCPTool):
        # Returned MCP errors carry the remote payload. A transport failure
        # has no remote result and may leave the operation unconfirmed.
        return bool(result.content or "mcp_structured_content" in (result.raw_output or {}))
    return True


def child_reply(
    call: ToolCallRecord, result: ToolResult, content: str, error: str | None,
    *, text_modified: bool,
) -> ToolResult:
    """Use only approved program data or the final, filtered text."""
    decision = (call.policy_decision or {}).get("decision")
    if result.permission_request:
        if decision == "denied":
            return ToolResult(success=False, error=f"Permission denied for {call.name}.")
        if decision == "error":
            return ToolResult(success=False, error=f"Approval failed for {call.name}.")
        return ToolResult(
            success=False, permission_request=result.permission_request,
            error=f"APPROVAL_REQUIRED: {call.name} requires approval.",
        )
    original = call.execution_result
    # Explicit replacement (even with identical text) and legacy text changes
    # invalidate the out-of-band result, including page offsets and warnings.
    unchanged = (
        not text_modified and original is not None
        and content == result.content == original.content
        and error == result.error == original.error
        and result.success == original.success
    )
    if not result.success:
        detail = (error or "").partition("\n\nTraceback:")[0]
        if (unchanged and result.error_kind == original.error_kind
                and not call.hook_rejection and decision in (None, "approved")
                and not original._invocation_rejected and not original.permission_request):
            # Schema validation happens before execution. Only the host's
            # structured validation result is recoverable, never an error prefix.
            raw = original.raw_output or {}
            if (call.allowed and raw.get("code") == "INVALID_TOOL_ARGUMENTS"
                    and raw.get("tool") == call.name and raw.get("issues")):
                return ChildReply(success=False, error_kind="business", result_kind="text", error=detail)
            if call.duplicate_query and call.name == "web_search" and original.error_kind == "business":
                return ChildReply(success=False, error_kind="business", result_kind="text",
                                  error=f"DUPLICATE_QUERY: {detail}")
            # Only a completed process supplies program_data. A launch failure or
            # policy rejection can also carry a synthetic exit code.
            if call.executed and call.allowed and call.name == "bash" and original.program_data is not None:
                return ChildReply(success=False, error=detail, result_kind="bash",
                                  program_data=original.program_data)
            if call.executed and call.allowed and _ordinary_failure(call, original):
                missing = call.name == "read_file" and type(original) is MissingFileResult
                if call.name == "web_extract":
                    # Classification comes from the trusted server, never the message.
                    detail = detail.removeprefix("Error executing tool web_extract: ")
                    if not detail.startswith("WEB_VERIFICATION_REQUIRED:"):
                        detail = f"WEB_EXTRACT_FAILED: {detail}"
                return ChildReply(success=False, error_kind="business", error=detail,
                                  result_kind="missing_file" if missing else "text")
        return ToolResult(success=False, error=detail or f"{call.name} failed")
    if (result.image_content and result.image_context_eligible) or result.transient_followup_content:
        return ToolResult(
            success=False,
            error=f"{call.name} completed but run_code cannot return attachments. Do not replay it.",
        )
    if not unchanged:
        return ChildReply(success=True, content=content, result_kind="text")
    if call.name == "glob" and call.requested_name == "glob":
        raw = result.raw_output or {}
        # Incomplete glob pages keep the returned paths only in raw_output.
        # Read them only after the result-text hook checks above.
        return ChildReply(success=True, content=content, result_kind="paths",
                          program_data=raw.get("files", result.program_data),
                          page={"truncated": bool(raw.get("truncated"))})
    if call.name == "read_file" and call.requested_name == "read_file":
        return _read_page(result, content)
    if call.name == "bash":
        return ChildReply(success=True, content=content, result_kind="bash", program_data=result.program_data)
    if call.requested_name == "call_tool":
        # Preserve text for existing shortcut references. Never use raw MCP
        # structuredContent here: it has not passed through result-text hooks.
        kind = "mcp" if call.name not in SHORTCUTS else "text"
    else:
        kind = SHORTCUTS[call.name].result
    data = result.program_data if call.requested_name != "call_tool" and call.name != "web_search" else None
    return ChildReply(success=True, content=content, result_kind=kind, program_data=data)
