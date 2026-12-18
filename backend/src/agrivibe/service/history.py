"""Reconstruct chronological conversation turns from LangGraph checkpoints.

Reads `messages`, `requirements`, and `findings` directly from LangGraph's stored
checkpoint state (`AsyncPostgresSaver` or `InMemorySaver`) without duplicating
message storage into a separate table.

Guarantees:
- Preserves chronological order of turns.
- Excludes internal `SystemMessage` entries.
- Records tool calls invoked during each turn in execution order.
- Handles `return_direct` `ToolMessage` answers (e.g. `ask_advisory_agent`).
- Marks incomplete/interrupted turns with `answer=""` and `complete=False` without
  fabricating missing responses.
- Attaches checkpoint-level `requirements` and `findings` only where present on the
  latest turn (never fabricating historical findings for earlier turns).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

# Tools configured with `return_direct=True` whose ToolMessage content is a farmer-facing answer.
# Any other trailing ToolMessage represents an interrupted turn before the orchestrator replied.
RETURN_DIRECT_TOOLS: frozenset[str] = frozenset({"ask_advisory_agent"})


@dataclass(frozen=True)
class ReconstructedTurn:
    """One reconstructed farmer turn from a LangGraph checkpoint."""

    message: str
    answer: str
    tools_called: list[str] = field(default_factory=list)
    requirements: dict[str, str] | None = None
    findings: dict[str, Any] = field(default_factory=dict)
    complete: bool = True


def _extract_message_text(message: BaseMessage) -> str:
    """Safely extract plain text from a LangChain message without fabricating content."""
    text_attr = getattr(message, "text", None)
    if isinstance(text_attr, str):
        return text_attr
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return ""


def _tool_names_in_turn(turn_messages: Sequence[BaseMessage]) -> list[str]:
    names: list[str] = []
    for msg in turn_messages:
        if isinstance(msg, AIMessage):
            for call in getattr(msg, "tool_calls", None) or []:
                name = call.get("name") if isinstance(call, Mapping) else None
                if isinstance(name, str) and name:
                    names.append(name)
    return names


def reconstruct_turns_from_messages(
    messages: Sequence[BaseMessage],
    *,
    requirements: Mapping[str, Any] | None = None,
    findings: Mapping[str, Any] | None = None,
    return_direct_tools: AbstractSet[str] = RETURN_DIRECT_TOOLS,
) -> list[ReconstructedTurn]:
    """Group a chronological LangGraph message list into `ReconstructedTurn` items."""
    filtered = [msg for msg in messages if not isinstance(msg, SystemMessage)]
    human_indices = [idx for idx, msg in enumerate(filtered) if isinstance(msg, HumanMessage)]
    if not human_indices:
        return []

    sanitized_requirements: dict[str, str] | None = None
    if isinstance(requirements, Mapping) and requirements:
        sanitized_requirements = {
            str(k): str(v) for k, v in requirements.items() if isinstance(k, str) and v is not None
        }

    sanitized_findings: dict[str, Any] = (
        dict(findings) if isinstance(findings, Mapping) and findings else {}
    )

    turns: list[ReconstructedTurn] = []
    for pos, start in enumerate(human_indices):
        end = human_indices[pos + 1] if pos + 1 < len(human_indices) else len(filtered)
        slice_msgs = filtered[start:end]
        human_text = _extract_message_text(slice_msgs[0])
        rest = slice_msgs[1:]
        tools = _tool_names_in_turn(rest)

        answer = ""
        complete = False
        if rest:
            last = rest[-1]
            if isinstance(last, AIMessage):
                text = _extract_message_text(last).strip()
                has_pending_tools = bool(getattr(last, "tool_calls", None))
                if text and not has_pending_tools:
                    answer = _extract_message_text(last)
                    complete = True
            elif isinstance(last, ToolMessage):
                # Only explicitly approved return_direct tools (currently ask_advisory_agent)
                # terminate a turn with a farmer-facing answer. Any other trailing ToolMessage
                # means the turn was interrupted before the orchestrator produced an AIMessage.
                tool_name = getattr(last, "name", None)
                if isinstance(tool_name, str) and tool_name in return_direct_tools:
                    text = _extract_message_text(last).strip()
                    if text:
                        answer = _extract_message_text(last)
                        complete = True

        is_latest = pos == len(human_indices) - 1
        turns.append(
            ReconstructedTurn(
                message=human_text,
                answer=answer,
                tools_called=tools,
                requirements=sanitized_requirements if is_latest else None,
                findings=sanitized_findings if is_latest else {},
                complete=complete,
            )
        )

    return turns


def reconstruct_turns_from_checkpoint(
    checkpoint_tuple: Any,
    *,
    return_direct_tools: AbstractSet[str] = RETURN_DIRECT_TOOLS,
) -> list[ReconstructedTurn]:
    """Reconstruct turns from a LangGraph `CheckpointTuple` (or raw checkpoint dict)."""
    if checkpoint_tuple is None:
        return []

    checkpoint = getattr(checkpoint_tuple, "checkpoint", checkpoint_tuple)
    if not isinstance(checkpoint, Mapping):
        return []

    channel_values = checkpoint.get("channel_values")
    if not isinstance(channel_values, Mapping):
        return []

    raw_messages = channel_values.get("messages")
    if not isinstance(raw_messages, Sequence) or isinstance(raw_messages, (str, bytes)):
        return []

    messages = [msg for msg in raw_messages if isinstance(msg, BaseMessage)]
    return reconstruct_turns_from_messages(
        messages,
        requirements=channel_values.get("requirements"),
        findings=channel_values.get("findings"),
        return_direct_tools=return_direct_tools,
    )
