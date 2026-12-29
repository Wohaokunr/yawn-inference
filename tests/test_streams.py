import unittest
from types import SimpleNamespace

from yawn_inference import (
    Delta,
    InferenceError,
    StreamCollector,
    response_deltas,
    usage_tokens,
)


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_refused_stream_never_exposes_a_call(self):
        async def chunks():
            call = SimpleNamespace(
                index=0,
                id="abc",
                function=SimpleNamespace(name="write", arguments="{}"),
            )
            for delta, finish in [
                (SimpleNamespace(tool_calls=[call]), None),
                (SimpleNamespace(refusal="blocked"), "tool_calls"),
            ]:
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=delta, finish_reason=finish)]
                )

        state = StreamCollector()
        async for part in response_deltas(chunks(), responses=False, idle_timeout=1):
            state.feed(part)
        self.assertEqual(state.result().finish, "content_filter")
        self.assertEqual(state.result().calls, ())

    def test_arguments_require_an_index(self):
        for index in (None, True, -1):
            with self.assertRaises(InferenceError):
                StreamCollector().feed(Delta(index=index, arguments="{}"))

    def test_incomplete_usage_does_not_mean_zero(self):
        def usage(**fields):
            return usage_tokens({"usage": fields}).get("total_tokens")

        self.assertEqual(usage(input_tokens=3, output_tokens=4), 7)
        self.assertEqual(usage(prompt_tokens=0, completion_tokens=0), 0)
        self.assertIsNone(usage(input_tokens=4))
        self.assertIsNone(usage(total_tokens=True))
