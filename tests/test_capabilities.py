"""The queried grant must be the grant that actually reaches the transport."""

import json
import unittest
from dataclasses import FrozenInstanceError, replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2
from wire import wire

from yawn_inference import (
    Client,
    Completion,
    Endpoint,
    InferenceError,
    ModelCapabilities,
    Provider,
    Question,
    Request,
    Route,
    decide,
)

URL = "https://gateway.invalid/v1"
LUNA = "gpt-6-luna"
Q = Question("q", "OK?")


class Grants(unittest.IsolatedAsyncioTestCase):
    def test_route_binding_and_legacy_positional(self):
        p = Provider(
            "private",
            "credential",
            base_url=URL,
            proxy="http://who:proxy-secret@proxy.invalid",
            generation=ModelCapabilities(),
        )
        r = Route("alias", provider=p)
        self.assertEqual(p.route("alias"), r)
        self.assertEqual(len({r, replace(r)}), 1)
        self.assertIs(r.identity, p.identity)
        self.assertIs(replace(r, model="alias2").provider, p)
        self.assertEqual((r.base_url, r.key, r.proxy), (URL, p.key, p.proxy))
        raw = Route("alias", URL, p.key, "chat", p.proxy, {"text"}, True)
        self.assertEqual(raw.recovery_key, r.recovery_key)
        self.assertNotEqual(raw, r)
        self.assertEqual(
            replace(raw, key="new", proxy=None), Route("alias", URL, "new")
        )
        # Host callbacks can be partials containing private configuration.
        callback = partial(AsyncMock(), "synthetic-private-value")
        configured = replace(p, ocr=callback, search=callback, decisions=callback)
        for private in (URL, p.key, "proxy-secret", "synthetic-private-value"):
            self.assertNotIn(private, repr((p, r, raw, configured)))
        with self.assertRaises(FrozenInstanceError):
            r.model = "changed"
        for field in ("base_url", "key", "proxy"):
            with self.assertRaisesRegex(ValueError, "provider"):
                replace(r, **{field: "other"})

    def test_protocol_model_and_quota(self):
        for name in ("mistral", "perplexity", "deepseek"):
            p = Provider(name, "local")
            self.assertIsNone(p.question_limit)
            self.assertIsNone(p.decisions)
            self.assertIs(p.route(LUNA).capabilities.decisions, False)
        ai = Provider("openai", "local")
        self.assertEqual((ai.decisions, ai.question_limit), ("openai", 400))
        self.assertIs(ai.route(LUNA).capabilities.decisions, True)
        self.assertIs(ai.route("gpt-4o").capabilities.decisions, False)
        self.assertIs(ai.route("unlisted").capabilities.decisions, None)
        router = Provider("openrouter", "local")
        self.assertIs(router.route("typesafe/jev-1.14").capabilities.decisions, True)
        self.assertIsNone(router.question_limit)
        gate = Provider(
            "private", "local", base_url=URL, generation=ModelCapabilities()
        )
        self.assertIsNone(gate.route(LUNA).capabilities.decisions)
        self.assertIsNone(gate.question_limit)
        explicit = replace(gate, decisions="openai", max_questions=12)
        self.assertEqual(explicit.question_limit, 12)
        self.assertIs(explicit.route("alias").capabilities.decisions, True)
        self.assertIs(
            explicit.route(
                "alias", limits=ModelCapabilities(decisions=False)
            ).capabilities.decisions,
            False,
        )
        self.assertIsNone(
            gate.route(
                LUNA, limits=ModelCapabilities(decisions=True)
            ).capabilities.decisions
        )
        self.assertIsNone(
            Provider("openai", "local", base_url=URL)
            .route(LUNA)
            .capabilities.json_schema
        )
        blocked = replace(
            ai, generation=ModelCapabilities(protocol="openai", decisions=False)
        )
        self.assertIs(blocked.route(LUNA).capabilities.decisions, False)
        self.assertIs(blocked.route(LUNA).capabilities.json_schema, True)
        for kwargs in (
            {"decisions": "openrouter"},
            {"generation": ModelCapabilities(protocol="deepseek")},
        ):
            with self.assertRaises(ValueError):
                replace(ai, **kwargs).route(LUNA)
        with self.assertRaises(ValueError):
            Provider("mistral", "local", max_questions=42)

    async def test_no_accidental_protocol(self):
        private = Provider(
            "private", "local", base_url=URL, generation=ModelCapabilities()
        )
        ai = Provider("openai", "local")
        with wire(lambda _: self.fail("unexpected network")):
            for route in (
                private.route(LUNA),
                ai.route("unknown"),
                ai.route("gpt-4o"),
                Provider("deepseek", "local").route(LUNA),
                ai.route(LUNA, limits=ModelCapabilities(decisions=False)),
            ):
                with self.assertRaisesRegex(InferenceError, "unsupported_decisions"):
                    await decide(route, "hello", questions=[Q])

    async def test_host_sized_batches_include_legacy_endpoint(self):
        url = "https://routellm.abacus.ai/v1"

        # Host constructs two common questions, fourteen segments and one per pack.
        def batch(n):
            return tuple(Question(f"q{i}", "Relevant?") for i in range(n))

        self.assertEqual([2 + 14 + n for n in (1, 16)], [17, 32])
        sent = []

        def receive(req):
            sent.append(json.loads(req.content))
            return httpx2.Response(
                200,
                json={
                    "answers": [
                        {"name": q["name"], "type": "predicate", "probability": 0.6}
                        for q in sent[-1]["questions"]
                    ]
                },
            )

        route = Provider("routellm", "local", max_questions=11).route(LUNA)
        alias = Provider("gateway", "local", base_url=url, decisions="openai").route(
            LUNA
        )
        create = AsyncMock()
        borrowed = Endpoint(
            SimpleNamespace(base_url=url, decisions=SimpleNamespace(create=create)),
            LUNA,
            1,
        )
        with wire(receive):
            for n in (11, 17, 32):
                qs = batch(n)
                for r in (route, alias, Route(LUNA, url, "local")):
                    with self.assertRaisesRegex(InferenceError, "question_limit_10"):
                        await decide(r, "evidence", questions=qs)
                with self.assertRaisesRegex(InferenceError, "question_limit_10"):
                    await borrowed.decide(Request(()), [q.encode() for q in qs])
            self.assertFalse(sent)
            create.assert_not_called()
            result = await decide(route, "evidence", questions=batch(10))
            self.assertEqual(result["q0"].value, 0.6)
            self.assertEqual(len(sent), 1)
            # A capable endpoint receives the complete host plan, once per batch.
            async with Client(Provider("openai", "local").route(LUNA)) as client:
                for n in (17, 32):
                    plan = await client.decide("evidence", questions=batch(n))
                    self.assertEqual(len(plan.answers), n)
                    self.assertEqual(plan[f"q{n - 1}"].value, 0.6)
        self.assertEqual([len(body["questions"]) for body in sent], [10, 17, 32])

    async def test_limits_survive_custom_transport_and_native_format(self):
        profile = ModelCapabilities(
            protocol="openai", json_schema=True, functions="enabled", context_window=100
        )
        limits = ModelCapabilities(
            json_schema=False,
            functions="disabled",
            max_output_tokens=7,
            reasoning_none=False,
            image_input=False,
        )
        r = Provider(
            "test", "local", base_url=URL, generation=profile, decisions="openai"
        ).route(
            "m", api="responses", modalities=frozenset({"text", "image"}), limits=limits
        )
        fn = {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
        }
        schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object"},
                "strict": True,
            },
        }
        transport = AsyncMock()
        transport.complete.return_value = Completion("ok")
        async with Client(r, transport=transport) as client:
            for req, reason in (
                (Request((), tools=(fn,)), "unsupported_function_mode"),
                (Request((), response_format=schema), "unsupported_format"),
                (Request((), reasoning_effort="none"), "unsupported_reasoning"),
                (Request((), input_reserve=95, max_tokens=6), "context_limit"),
                (
                    Request((), extra_body={"n": 2}, token_budget=3),
                    "conflicting_extra_body",
                ),
                (
                    Request(
                        (), extra_body={"stream_options": {"include_usage": False}}
                    ),
                    "conflicting_extra_body",
                ),
            ):
                with (
                    self.subTest(reason=reason),
                    self.assertRaisesRegex(InferenceError, reason),
                ):
                    await client.complete(req)
            transport.complete.assert_not_called()
            await client.complete("test")
            self.assertEqual(transport.complete.await_args.args[1].max_tokens, 7)
        sent = []
        with wire(lambda req: sent.append(req)):
            with self.assertRaisesRegex(InferenceError, "unsupported_format"):
                async with Client(r) as client:
                    await client.complete(Request((), response_format=schema))
            with self.assertRaisesRegex(InferenceError, "unsupported_modality"):
                await decide(
                    r,
                    "x",
                    questions=[replace(Q, images=("data:image/png;base64,AA==",))],
                )
        self.assertEqual(sent, [])

    def test_separate_generation_and_decision_grants(self):
        official = Provider("openai", "local")
        r = official.route(LUNA, api="responses")
        tighter = replace(official, max_questions=3).route(LUNA, api="responses")
        self.assertEqual(r.recovery_key, tighter.recovery_key)
        self.assertEqual(
            r.capabilities.background_windows, tighter.capabilities.background_windows
        )
        self.assertIsNone(
            official.route(
                "unknown", limits=ModelCapabilities(json_schema=True)
            ).capabilities.json_schema
        )
        with self.assertRaisesRegex(ValueError, "protocol"):
            replace(r, limits=ModelCapabilities(protocol="deepseek"))
        with self.assertRaisesRegex(ValueError, "protocol"):
            Provider(
                "private",
                "local",
                base_url="https://api.deepseek.com",
                decisions="openai",
            )
        with self.assertRaisesRegex(ValueError, "protocol"):
            Provider(
                "private",
                "local",
                base_url="https://openrouter.ai/api/v1",
                decisions="openai",
            )
        with self.assertRaisesRegex(ValueError, "ceiling"):
            ModelCapabilities(max_output_tokens=-3)
        # A gateway can offer generation and Decisions on unrelated wire protocols.
        custom = Provider(
            "lab",
            "local",
            base_url=URL,
            generation=ModelCapabilities(protocol="deepseek", json_schema=True),
            decisions="openrouter",
        )
        alias = custom.route("test", api="responses")
        self.assertEqual(alias.capabilities.protocol, "deepseek")
        self.assertTrue(alias.capabilities.decisions)
        self.assertTrue(alias.capabilities.json_schema)
