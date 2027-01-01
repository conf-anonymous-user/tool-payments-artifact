"""One episode: an agent works through a BFCL multi-turn task with the tools of one menu."""

import json
from dataclasses import dataclass, field
from typing import Protocol

from wice import bfcl
from wice.providers import canonical_call, resolve, tools_for

SYSTEM_PROMPT = (
    "You are an assistant that completes the user's requests by calling the available tools. "
    "Call tools as needed, then answer briefly once the request is done."
)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, as the model produced it


@dataclass
class Reply:
    content: str
    tool_calls: list = field(default_factory=list)
    reasoning: str = ""  # reasoning the server returns apart from the content


class Model(Protocol):
    def chat(self, messages: list, tools: list) -> Reply: ...


@dataclass
class Episode:
    success: bool
    calls: list  # one dict per tool call: turn, step, provider, function, valid
    steps: int
    turns_passed: int  # leading turns that pass the checker
    turns: int
    error: str = ""
    stream: str = ""  # the state that the score is taken from: shared ("") or a listing's own

    @property
    def progress(self) -> float:
        return self.turns_passed / self.turns


def run_episode(model: Model, task: bfcl.Task, menu: tuple, run_id: str) -> Episode:
    tools = tools_for(menu, task.excluded)
    backends = sorted({p.backend for p in menu} | set(task.involved))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Per state that can complete the task, then per turn and step: the canonical calls that
    # reached it. The shared instances are one state. A listing with its own instance of a needed
    # backend gives another: its instance with the shared instances of the other backends.
    own = {p.state: p.backend for p in menu if p.state and p.backend in task.involved}
    decoded = {stream: [] for stream in ["", *sorted(own)]}
    calls = []
    steps = 0
    limit_turn = None
    try:
        for turn, user_messages in enumerate(task.turns):
            messages.extend(user_messages)
            turn_steps = {stream: [] for stream in decoded}
            for step in range(bfcl.MAX_STEPS_PER_TURN):
                reply = model.chat(messages, tools)
                steps += 1
                if not reply.tool_calls:
                    messages.append({"role": "assistant", "content": reply.content})
                    break
                messages.append(_assistant_message(reply))
                step_calls = {stream: [] for stream in decoded}
                for call in reply.tool_calls:
                    record = {"turn": turn, "step": step, "tool": call.name, "provider": None}
                    try:
                        provider, function = resolve(call.name, menu)
                        arguments = json.loads(call.arguments or "{}")
                        if not isinstance(arguments, dict):
                            raise TypeError("arguments are not an object")
                        canonical = canonical_call(function, arguments)
                    except (KeyError, ValueError, TypeError) as e:
                        output = f"Error: {e}"
                        record["valid"] = False
                    else:
                        record.update(provider=provider.name, function=function, valid=True)
                        if provider.state:
                            [output] = bfcl.execute(
                                [canonical], task, [provider.backend], f"{run_id}_{provider.state}"
                            )
                        else:
                            [output] = bfcl.execute([canonical], task, backends, run_id)
                        if provider.backend in task.involved:
                            for stream, calls_of_stream in step_calls.items():
                                if provider.state == stream or (
                                    not provider.state and provider.backend != own.get(stream)
                                ):
                                    calls_of_stream.append(canonical)
                    calls.append(record)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
                for stream in decoded:
                    turn_steps[stream].append(step_calls[stream])
            else:
                # BFCL counts a turn that reaches the step limit as failed.
                limit_turn = turn
            for stream, turns_of_stream in decoded.items():
                turns_of_stream.append(turn_steps[stream])
            if limit_turn is not None:
                break
        # Turns never reached count as unanswered.
        # The task counts as done as far as the best state got.
        passed, best = -1, ""
        for stream, turns_of_stream in decoded.items():
            turns_of_stream.extend([] for _ in range(len(task.turns) - len(turns_of_stream)))
            score = bfcl.turns_passed(turns_of_stream, task, f"{run_id}_{stream}")
            if score > passed:
                passed, best = score, stream
        error = ""
        if limit_turn is not None:
            passed = min(passed, limit_turn)
            error = f"step limit in turn {limit_turn}"
        total = len(task.turns)
        return Episode(passed == total, calls, steps, passed, total, error, best)
    finally:
        bfcl.release(run_id)


def _assistant_message(reply: Reply) -> dict:
    message = {
        "role": "assistant",
        "content": reply.content or None,
        "tool_calls": [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments},
            }
            for c in reply.tool_calls
        ],
    }
    # Reasoning models served with a reasoning parser expect their reasoning back after a call.
    if reply.reasoning:
        message["reasoning_content"] = reply.reasoning
    return message
