import asyncio
import unittest

from yawn_inference import RequestQueue


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_and_cancellation_between_limits_release_background(self):
        queue = RequestQueue(1, 1)
        async with queue.slot(1):
            with self.assertRaises(asyncio.TimeoutError):
                async with queue.slot(0.01, priority="background"):
                    self.fail()

            async def wait():
                async with queue.slot(1, priority="background"):
                    self.fail()

            waiting = asyncio.create_task(wait())
            while not queue._background.locked():
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            waiting.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiting
        async with queue.slot(1, priority="background") as remaining:
            self.assertTrue(0 < remaining <= 1)
        self.assertEqual(queue.snapshot()["lanes"]["background"]["queue_timeouts"], 1)
