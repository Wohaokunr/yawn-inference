"""Run with the base wheel. A local price list streams one quote per product."""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import replace

from yawn_inference import (
    Client,
    Delta,
    InferenceError,
    ModelCapabilities,
    Prompt,
    Provider,
    Request,
    Tool,
    Turn,
    collect_stream,
)

PRICE = Tool(
    "price",
    "按品名查单价",
    {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    },
)


async def quotes(prompt: Prompt) -> AsyncGenerator[Delta, None]:
    """The first exchange asks the application for prices. The next uses its answers."""
    last = prompt.turns[-1]
    if last.role == "user":
        names = last.text.split()
        if not names or PRICE not in prompt.tools:
            raise InferenceError("invalid_query")
        for index, name in enumerate(names):
            yield Delta(
                index=index,
                call_id=str(index),
                name=PRICE.name,
                arguments=json.dumps({"name": name}),
            )
        yield Delta(finish="tool_calls", continuation=names)
        return

    outputs = {t.call_id: t.text for t in prompt.turns if t.role == "tool"}
    assistant = next(t for t in prompt.turns if t.role == "assistant")
    names = assistant.continuation
    if not isinstance(names, list):
        raise InferenceError("missing_order")
    for index, name in enumerate(names):
        yield Delta(text=f"{name} {outputs[str(index)]} 元\n")
    yield Delta(finish="stop", usage={"items": len(names)})


async def main() -> None:
    prices = {"茶": 6, "咖啡": 12}
    allowed = True

    async def current() -> bool:
        return allowed

    route = Provider(
        "quotes-v1",
        stream=quotes,
        current=current,
        generation=ModelCapabilities(functions="enabled"),
    ).route("menu")
    order = Request((Turn("user", "茶 咖啡"),), (PRICE,))
    async with Client(route) as client:
        first = await collect_stream(client.stream(order))
        results = []
        for call in first.calls:
            args = json.loads(call.arguments)
            if (
                call.name != PRICE.name
                or set(args) != {"name"}
                or args["name"] not in prices
            ):
                raise ValueError("Invalid price query")
            await client.check_access(order)
            results.append(Turn("tool", str(prices[args["name"]]), call.id))

        follow = replace(order, messages=(*order.messages, first.turn(), *results))
        result = await collect_stream(client.stream(follow))
        print(result.text, end="")
        print(client.usage["items"], "项")

        # A preview is never a committed result. Close it even on an early return.
        async with aclosing(client.stream(follow)) as preview:
            print("只预览第一条", (await anext(preview)).text.strip())

        allowed = False
        try:
            await collect_stream(client.stream(follow))
        except InferenceError as error:
            if error.kind != "revoked":
                raise
            print("已撤权")


if __name__ == "__main__":
    asyncio.run(main())
