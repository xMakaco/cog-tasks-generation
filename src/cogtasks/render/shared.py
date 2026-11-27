"""Text that is identical in every framing: world rules, questions and answer-format instructions.

Only the presentation of the facts differs between framings; everything here is shared verbatim.
"""

from __future__ import annotations

from functools import singledispatch

from cogtasks.core.ir import Query, RouteQuery

WORLD_RULES = "Every passage can be used in both directions."


@singledispatch
def question_text(query: Query) -> str:
    raise NotImplementedError(f"no question text for {type(query).__name__}")


@question_text.register
def _(query: RouteQuery) -> str:
    return f"What is the shortest route from the {query.start} to the {query.target}?"


@singledispatch
def answer_instructions(query: Query) -> str:
    raise NotImplementedError(f"no answer instructions for {type(query).__name__}")


@answer_instructions.register
def _(query: RouteQuery) -> str:
    return (
        "Answer only with the sequence of directions to take, separated by commas "
        "(for example: north, east, east). Use only the words north, south, east and west."
    )


def task_block(query: Query) -> str:
    return f"{question_text(query)}\n{answer_instructions(query)}"


def the(room: str) -> str:
    return f"the {room}"


def join_list(items: list[str]) -> str:
    """'a', 'a and b', 'a, b, and c'."""
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]
