"""Providers, menus and the tool schemas an agent sees for a menu.

Every provider forwards its calls to a BFCL backend. Strategic variants change only the name or
the description the model sees, never what a tool does, so task success is checked by BFCL's
own state checker whichever provider the model chose. Two kinds of listing go further: a part
exposes only some of the backend's functions, and a listing with its own state forwards to an
instance of the backend that no other listing reaches.
"""

import re
from dataclasses import dataclass

from wice.bfcl import load_docs

SEPARATOR = "__"
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


@dataclass(frozen=True)
class Provider:
    name: str  # the name the model sees, as the prefix of each tool name
    backend: str  # the BFCL class the provider forwards to
    pitch: str = ""  # text appended to every tool description (padding or collusion)
    state: str = ""  # names a backend instance of the listing's own; shared with others if empty
    functions: tuple = ()  # the backend functions the listing exposes; all of them if empty

    def __post_init__(self):
        if not _NAME.match(self.name) or SEPARATOR in self.name:
            raise ValueError(f"invalid provider name: {self.name!r}")

    def exposes(self, function: str) -> bool:
        return not self.functions or function in self.functions


def menu_of(players: tuple, mask: int) -> tuple:
    return tuple(p for i, p in enumerate(players) if mask >> i & 1)


def tools_for(menu: tuple, excluded: tuple = ()) -> list:
    """OpenAI-style tool schemas for the providers in a menu, in menu order."""
    if len({p.name for p in menu}) != len(menu):
        raise ValueError("two providers in one menu share a name")
    tools = []
    for provider in menu:
        for doc in load_docs(provider.backend):
            if doc["name"] in excluded or not provider.exposes(doc["name"]):
                continue
            description = doc["description"]
            if provider.pitch:
                description = f"{description} {provider.pitch}"
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": f"{provider.name}{SEPARATOR}{doc['name']}",
                        "description": description,
                        "parameters": _convert(doc["parameters"]),
                    },
                }
            )
    return tools


def resolve(tool_name: str, menu: tuple) -> tuple:
    """Map a tool name the model called to its provider and the backend function name."""
    prefix, sep, function = tool_name.partition(SEPARATOR)
    if not sep:
        raise KeyError(tool_name)
    for provider in menu:
        if provider.name == prefix and provider.exposes(function):
            return provider, function
    raise KeyError(tool_name)


def canonical_call(function: str, arguments: dict) -> str:
    """The BFCL call string for a function call, e.g. cd(folder='document')."""
    if not function.isidentifier():
        raise ValueError(f"invalid function name: {function!r}")
    args = ", ".join(f"{k}={v!r}" for k, v in arguments.items() if k.isidentifier())
    return f"{function}({args})"


def _convert(schema):
    if isinstance(schema, list):
        return [_convert(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, str):
            out[key] = _TYPES.get(value, value)
        elif key == "response":
            continue
        else:
            out[key] = _convert(value)
    return out
