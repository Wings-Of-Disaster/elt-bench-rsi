"""Decode an explicit model tool call without inventing or rewriting arguments."""
from __future__ import annotations

import json

TOOLS = {"inspect", "configure_load", "run_load", "sql", "submit"}


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate action key")
        result[key] = value
    return result


def text_content(message):
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part["text"] for part in content if part.get("type") == "text")
    raise ValueError("Unsupported action content")


def _field(value, name):
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def native_reply_id(message):
    calls = message.get("tool_calls") or []
    if len(calls) == 1:
        value = _field(calls[0], "id")
        if isinstance(value, str) and value:
            return value
    return None


def decode_model_action(message):
    """Accept one native call or one text JSON action, ignoring thinking blocks.

    Multiple calls, conflicting text/calls, unknown tools and duplicate keys
    are rejected before the warehouse sees an action. SQL strings stay intact.
    """
    if message.get("unparsed_tool_calls"):
        raise ValueError("Unparsed native tool call")
    content = text_content(message).strip()
    calls = message.get("tool_calls") or []
    if calls:
        if len(calls) != 1 or content:
            raise ValueError("Return one tool call or one text action, not both")
        function = _field(calls[0], "function")
        name, arguments = _field(function, "name"), _field(function, "arguments")
        if not isinstance(arguments, str):
            raise ValueError("Native tool arguments must be JSON")
        action = {"tool": name, "args": json.loads(arguments, object_pairs_hook=_unique_keys)}
    else:
        action = json.loads(content, object_pairs_hook=_unique_keys)
    if (not isinstance(action, dict) or set(action) != {"tool", "args"}
            or not isinstance(action["tool"], str) or action["tool"] not in TOOLS
            or not isinstance(action["args"], dict)):
        raise ValueError("Expected one supported tool and object arguments")
    return action
