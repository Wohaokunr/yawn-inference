"""Two fresh interpreters share only the remote handle and a local receipt database."""

import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import httpx2
from wire import ASTRA, message, response, wire

from yawn_inference import Provider, RemoteJob, background

P = Provider("openai", "local", owner="ledger")


async def main(directory: Path) -> None:
    path = directory / "job.json"
    if not path.exists():

        def submit(req):
            assert req.method == "POST"
            data = json.loads(req.content)
            assert data["background"] and not data["store"] and not data["stream"]
            return httpx2.Response(
                200,
                json=response(
                    model=ASTRA.model, status="queued", metadata=data["metadata"]
                ),
            )

        with wire(submit):
            job = await background(P, "sensitive input")
            path.write_text(job.dumps(), encoding="utf-8")
        return
    job = RemoteJob.load(
        path.read_text(encoding="utf-8"), owner=P.owner, output_budget=2048
    )
    assert job.status == "unknown"

    def poll(req):
        assert req.method == "GET" and req.url.path.endswith("/" + job.id)
        row = response(
            message("validated"),
            model=job.model,
            metadata={"yawn_reference": job.reference},
            usage={"total_tokens": 18},
        )
        return httpx2.Response(200, json=row)

    def save(conn, item):
        conn.execute("INSERT INTO effects VALUES (?)", (item.result.text,))

    with wire(poll), closing(sqlite3.connect(directory / "receipts.db")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS effects(text TEXT)")
        ready = await job.wait(P)
        await ready.consume(P, db, save)
        again = await ready.poll(P)
        assert await again.consume(P, db, save) == ()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
