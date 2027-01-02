"""Public API only. This peer speaks two independent protocols and the OCR fixture."""

import asyncio
import json
import unittest
from dataclasses import replace

from ballot import vote
from catalog import lookup
from test_extension import scan
from wire import http_server

from yawn_inference import (
    Client,
    InferenceError,
    ModelCapabilities,
    Provider,
    Question,
    Request,
    decide,
    fetch,
    ocr,
    search,
)

PICK = Question("which", "Select", choices=(True, "true"))
RATE = Question("size", "Rate", levels=("light", "heavy"))
TEST = Question("ok", "Has a digit?")
SKIP = Question("secret", "Skip")
QS = (PICK, RATE, TEST, SKIP)


def ballot(payload):
    quote = payload["quote"]
    votes = []
    for name, text, kind, options in reversed(payload["checks"]):
        if text == "Skip":
            votes.append([name, "skip", None, None, []])
        elif kind == "test":
            votes.append(
                [name, kind, 0.9 if any(c.isdigit() for c in quote) else 0.1, None, []]
            )
        elif kind == "rate":
            votes.append(
                [name, kind, 0.7, 0.8, [[0, 0.3, options[0]], [1, 0.7, options[1]]]]
            )
        else:
            a, b = options if quote.startswith("yes") else options[::-1]
            votes.append(
                [
                    name,
                    kind,
                    a if quote != "missing" else None,
                    0.92,
                    [[a, 0.51], [b, 0.99 if quote == "invalid" else 0.49]],
                ]
            )
    if quote == "duplicate":
        votes[-1] = votes[0]
    return {"votes": votes, "units": 2 + len(quote)}


class Operations(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.seen = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.allowed = True
        server = http_server(self.respond)
        self.url, self.connections = await server.__aenter__()
        self.addAsyncCleanup(server.__aexit__, None, None, None)
        self.addCleanup(self.release.set)
        self.service = Provider(
            "desk", "local", base_url=self.url, owner="room", current=self.current
        )

    async def current(self):
        return self.allowed

    async def respond(self, method, path, headers, raw):
        body = json.loads(raw) if path != "/read" else raw.decode()
        self.seen.append((method, path, headers["Authorization"], body))
        if path == "/read":
            return 200, {"sheets": [{"number": 1, "body": body.upper()}]}
        if path == "/chat/completions":
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": body["messages"][0]["content"],
                        },
                    }
                ],
                "usage": {"total_tokens": 3},
            }
        if path == "/search":
            return 200, {
                "results": [
                    {
                        "url": "https://mirror.invalid",
                        "title": body["query"],
                        "snippet": "mirror",
                    }
                ]
            }
        text = body.get("terms", body.get("quote"))
        if text == "hold":
            self.started.set()
            await self.release.wait()
        if text == "deny":
            self.allowed = False
        if text == "error":
            return 503, {"error": "synthetic response must stay private"}
        if path == "/ballot":
            return 200, ballot(body)
        if path == "/lookup":
            pages = [
                [word, "https://catalog.invalid/" + str(i), text]
                for i, word in enumerate(text.split()[: body["take"]])
            ]
            if text == "bad":
                pages[0][1] = "file:///local"
            data = {"pages": pages}
            if text != "free":
                data["cost"] = -1 if text == "negative" else len(text)
            return 200, data
        return 404, {}

    async def test_web_only_and_usage(self):
        service = replace(self.service, search=lookup)
        async with Client(service) as client:
            self.assertEqual((await search(client, "free")).usage, {})
            hits = await search(client, "blue green yellow", limit=2)
            self.assertEqual([h.source.title for h in hits.hits], ["blue", "green"])
            self.assertEqual(hits.usage, {"catalog_units": 17})
            self.assertEqual(
                self.seen[-1],
                (
                    "POST",
                    "/lookup",
                    "Bearer local",
                    {"terms": "blue green yellow", "take": 2},
                ),
            )
            for call in [
                fetch(client, "https://test.invalid"),
                search(client, "x", images=True),
                search(client, "x", content=True),
                client.complete("text", route=service.route("m")),
                client.decide("text", route=service.route("m"), questions=[TEST]),
            ]:
                with self.assertRaisesRegex(InferenceError, "unsupported"):
                    await call
            self.assertEqual(len(self.seen), 2)
            for query, code in [
                ("bad", "invalid_search_result"),
                ("negative", "invalid_usage"),
            ]:
                with self.assertRaisesRegex(InferenceError, code):
                    await search(client, query)
            self.assertEqual(client.usage, {"attempts": 4, "catalog_units": 20})
        self.assertEqual(len(self.connections), 1)

    async def test_judge_only_no_evidence_flattening_or_extra_calls(self):
        p = replace(self.service, decisions=vote, max_questions=4)
        r = p.route("rater", modalities=frozenset({"text", "image"}))
        async with Client(r) as c:
            for case in (
                {"x": 1},
                [{"x": 1}],
                Request(({"role": "system", "content": "secret"},)),
                Request(({"role": "tool", "tool_call_id": "a", "content": "ok"},)),
                Request(
                    (
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": "secret",
                                    "prompt_cache_breakpoint": {"mode": "explicit"},
                                }
                            ],
                        },
                    )
                ),
            ):
                with self.assertRaisesRegex(InferenceError, "unsupported_evidence"):
                    await c.decide(case, questions=[TEST])
            for questions, error in [
                ([TEST, TEST], "invalid_question"),
                (QS + (Question("extra", "extra"),), "question_limit_4"),
                (
                    [replace(TEST, images=("data:image/png;base64,AA==",))],
                    "unsupported_evidence",
                ),
                ([replace(PICK, choices=("x", "x"))], "invalid_options"),
            ]:
                with self.assertRaisesRegex(InferenceError, error):
                    await c.decide("text", questions=questions)
            with self.assertRaisesRegex(InferenceError, "unsupported_generation"):
                await c.complete("text")
            self.assertFalse(self.seen)
            d = await c.decide("yes 7", questions=QS)
            self.assertEqual([a.name for a in d.answers], [q.name for q in QS])
            self.assertEqual([a.value for a in d.answers], [True, 0.7, 0.9, None])
            self.assertIsNone(d.values())
            self.assertEqual(d["secret"].type, "refusal")
            self.assertEqual(d["size"].probabilities[1].label, "heavy")
            self.assertIs(d["which"].select(margin=0.02), True)
            self.assertIsNone(d["which"].select(margin=0.021))
            self.assertEqual(d.usage, {"ballot_units": 7})
            self.assertEqual(
                self.seen[0][3]["checks"][0],
                ["which", "Select", "pick", [True, "true"]],
            )
            self.assertEqual(self.seen[0][3]["engine"], "rater")
            self.assertEqual(
                (await c.decide("no", questions=[PICK]))["which"].value, "true"
            )
            for value in ("invalid", "missing"):
                self.assertEqual(
                    (await c.decide(value, questions=[PICK]))["which"].type, "invalid"
                )
            with self.assertRaisesRegex(InferenceError, "invalid_decision") as error:
                await c.decide("duplicate", questions=[TEST, PICK])
            self.assertEqual(error.exception.usage, {"ballot_units": 11})
            self.assertEqual(c.usage, {"ballot_units": 40})
            self.assertEqual(len(self.seen), 5)

    async def test_cancel_error_and_inflight_revocation(self):
        p = replace(self.service, search=lookup, decisions=vote)
        for operation, unit, cost in (
            ("search", "catalog_units", 4),
            ("decide", "ballot_units", 6),
        ):
            self.allowed = True
            self.started.clear()
            self.release.clear()
            async with Client(p.route("judge"), timeout=3) as client:

                def ask(text, operation=operation):
                    return (
                        search(client, text)
                        if operation == "search"
                        else client.decide(text, questions=[TEST])
                    )

                job = asyncio.create_task(ask("hold"))
                await asyncio.wait_for(self.started.wait(), 2)
                job.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await job
                self.release.set()
                with self.assertRaisesRegex(InferenceError, "^server$"):
                    await ask("error")
                with self.assertRaisesRegex(InferenceError, "revoked") as denied:
                    await ask("deny")
                self.assertEqual(denied.exception.usage, {unit: cost})
                with self.assertRaisesRegex(InferenceError, "revoked"):
                    await ask("blocked")
                self.assertEqual(client.usage[unit], cost)
        self.assertEqual(len(self.seen), 6)

    async def test_named_credentials_and_single_service_ownership(self):
        p = replace(self.service, decisions=vote)
        routes = {
            key: replace(p, key=key, owner=key).route(key) for key in ("one", "two")
        }
        async with Client(routes) as c:
            await asyncio.gather(
                *(
                    c.decide(key, route=key, questions=[TEST])
                    for key in ("one", "two", "one")
                )
            )
            with self.assertRaisesRegex(InferenceError, "wrong_owner"):
                await c.decide(Request((), owner="one"), route="two", questions=[TEST])
            self.assertEqual(c.usage, {"ballot_units": 15})
        for _, _, auth, payload in self.seen:
            self.assertEqual(auth, "Bearer " + payload["engine"])
        async with Client(p) as client:
            result = await client.decide("a", questions=[TEST], route=p.route("one"))
        self.assertEqual(result, await decide(p.route("one"), "a", questions=[TEST]))

    async def test_swapping_only_search(self):
        p = replace(
            self.service,
            search=lookup,
            decisions=vote,
            ocr=scan,
            generation=ModelCapabilities(),
        )
        records = []
        for engine in (lookup, "perplexity"):
            r = replace(p, search=engine).route("desk", tools=False)
            self.assertFalse(r.tools)
            start = len(self.seen)
            async with Client(r) as c:
                reply = await c.complete("note")
                batch = await c.decide("note", questions=[TEST])
                doc = await ocr(c, b"note", name="note.pdf")
                usage = dict(c.usage)
                hits = await search(c, "note")
                self.assertEqual(c.usage["ballot_units"], 6)
                self.assertEqual(c.usage["total_tokens"], 3)
                self.assertEqual(c.usage["attempts"], 2)
                self.assertEqual(
                    c.usage.get("catalog_units"), 4 if engine == lookup else None
                )
                self.assertEqual(hits.hits[0].source.title, "note")
                with self.assertRaisesRegex(InferenceError, "unsupported_fetch"):
                    await fetch(c, "https://test.invalid")
                with self.assertRaisesRegex(InferenceError, "wrong_owner"):
                    await c.complete(Request((), owner="else"))
                records.append(
                    (self.seen[start:-1], usage, reply.text, batch, doc, r.recovery_key)
                )
        self.assertEqual(records[0], records[1])
        self.assertEqual(len(self.connections), 4)
