"""Public signatures, local links and executable documentation without network access."""

import ast
import inspect
import json
import os
import re
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import httpx
import httpx2
from test_decisions import result
from test_media import wavefile
from wire import deepseek_wire, message, response, wire

import yawn_inference as package

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def signatures():
    """Public calls only. Handles from context managers are not user constructors."""
    for name in package.__all__:
        obj = getattr(package, name)
        if name in {"Part", "ProviderUnavailableError"}:
            continue
        if name not in {
            "CodeInterpreter",
            "HostedTool",
            "RemoteJob",
            "Transport",
            "VoiceSession",
        }:
            yield name, obj
        if inspect.isclass(obj):
            for key, member in vars(obj).items():
                if not key.startswith("_") and (
                    inspect.isfunction(member)
                    or isinstance(member, (staticmethod, classmethod))
                ):
                    yield f"{name}.{key}", getattr(obj, key)


def signature(name, obj):
    sig = inspect.signature(obj)
    params = [
        p
        for p in sig.parameters.values()
        if p.name != "self" and not p.name.startswith("_")
    ]
    result = inspect.Signature.empty if inspect.isclass(obj) else sig.return_annotation
    text = str(sig.replace(parameters=params, return_annotation=result))
    for ann in [p.annotation for p in params] + [result]:
        if isinstance(ann, str):
            text = text.replace(repr(ann), ann)
    if hasattr(obj, "__wrapped__"):
        text = text.replace("AsyncIterator[", "AsyncContextManager[")
    return (
        ("async " if inspect.iscoroutinefunction(obj) else "")
        + name
        + text.replace("<factory>", "{}")
    )


class Manual(unittest.TestCase):
    def test_public_signatures(self):
        pages = "\n".join(p.read_text("utf-8") for p in (DOCS / "api").glob("*.md"))
        for name in package.__all__:
            self.assertIn(f"\n## {name}\n", pages)
        compact = " ".join(pages.split()).replace("( ", "(").replace(" )", ")")
        for name, obj in signatures():
            self.assertIn(signature(name, obj), compact, name)

    def test_links_and_programs(self):
        for path in [*DOCS.rglob("*.md"), *ROOT.glob("*.md")]:
            text = path.read_text("utf-8")
            for code in re.findall(r"(?ms)^```python\n(.*?)^```", text):
                ast.parse(code, filename=str(path))
            for ref in re.findall(r"\[[^]\n]*\]\(([^)\n]+)\)", text):
                parsed = urlsplit(ref)
                if not parsed.scheme and parsed.path:
                    target = path.parent / unquote(parsed.path)
                    self.assertTrue(target.exists(), (path, ref))
                    if parsed.fragment and target.suffix == ".md":
                        headings = re.findall(
                            r"(?m)^#+ (.*)$", target.read_text("utf-8")
                        )
                        self.assertIn(
                            unquote(parsed.fragment),
                            [
                                re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                                for h in headings
                            ],
                            (path, ref),
                        )

    def test_quickstart(self):
        requests = []

        def peer(req):
            requests.append(req.url.path)
            return httpx2.Response(200, json=response(message("OK")))

        readme = (ROOT / "README.md").read_text("utf-8")
        quickstart = re.search(r"(?ms)^```python\n(.*?)^```", readme)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", OPENAI_API_KEY="local"),
            wire(peer),
            patch(
                "socket.getaddrinfo",
                side_effect=AssertionError("unexpected network"),
            ),
        ):
            sample = Path(folder) / "quickstart.py"
            sample.write_text(quickstart[1], encoding="utf-8")
            runpy.run_path(str(sample), run_name="__main__")
            with patch("sys.argv", ["complete.py"]):
                runpy.run_path(str(ROOT / "examples/complete.py"), run_name="__main__")
        self.assertEqual(requests, ["/v1/responses"] * 2)

    def test_two_notices_one_client(self):
        requests = []

        def peer(req):
            requests.append(json.loads(req.content)["input"][0]["content"])
            return httpx2.Response(200, json=response(message("OK")))

        with (
            patch.dict("os.environ", OPENAI_API_KEY="local"),
            patch("sys.argv", ["complete.py", "甲", "乙"]),
            wire(peer) as clients,
        ):
            runpy.run_path(str(ROOT / "examples/complete.py"), run_name="__main__")
        self.assertEqual(len(clients), 1)
        self.assertEqual(requests, ["翻译成英文：甲", "翻译成英文：乙"])

    def test_shared_service_recipe(self):
        requests = []

        def model(req):
            requests.append(req.url.path)
            return httpx2.Response(200, json=response(message("ok")))

        def direct(req):
            requests.append(req.url.path)
            if req.url.path.endswith("/search"):
                return httpx.Response(200, json={"type": "text", "results": []})
            return httpx.Response(
                200,
                json={
                    "id": "demo",
                    "purpose": "text_recognition",
                    "page_count": 1,
                    "pages": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
                },
            )

        text = (DOCS / "guide/providers.md").read_text("utf-8")
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", DEEPSEEK_API_KEY="local"),
            wire(model) as sdk,
            deepseek_wire(direct) as http,
            patch(
                "socket.getaddrinfo", side_effect=AssertionError("unexpected network")
            ),
        ):
            path = Path(folder) / "notice.pdf"
            path.write_bytes(b"%PDF-1.7")
            sample = path.with_suffix(".py")
            sample.write_text(
                re.findall(r"(?ms)^```python\n(.*?)^```", text)[0], encoding="utf-8"
            )
            with patch("sys.argv", [str(sample), str(path)]):
                runpy.run_path(str(sample), run_name="__main__")
            self.assertEqual((len(sdk), len(http)), (1, 1))
        self.assertEqual(
            [p.rsplit("/", 1)[-1] for p in requests], ["responses", "search", "ocr"]
        )

    def test_guide(self):
        requests = []

        def openai(req):
            self.assertEqual(req.url.path, "/v1/decisions")
            questions = json.loads(req.content)["questions"]
            requests.extend(q["name"] for q in questions)
            return result(*({"name": q["name"], "type": "refusal"} for q in questions))

        def deepseek(req):
            action = req.url.path.rsplit("/", 1)[-1]
            requests.append(action)
            if action == "search":
                return httpx.Response(
                    200, json={"type": json.loads(req.content)["type"], "results": []}
                )
            if action == "ocr":
                return httpx.Response(
                    200,
                    json={
                        "id": "ocr-1",
                        "purpose": "rich_layout_recognition",
                        "page_count": 1,
                        "pages": [
                            {"index": 0, "text": "sample", "finish_reason": "stop"}
                        ],
                    },
                )
            if action == "asr":
                return httpx.Response(200, json={"text": "sample", "duration_ms": 10})
            self.assertEqual(action, "tts")
            return httpx.Response(200, content=wavefile())

        guide = (DOCS / "guide/README.md").read_text("utf-8")
        initial = Path.cwd()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", OPENAI_API_KEY="local", DEEPSEEK_API_KEY="local"),
            wire(openai),
            deepseek_wire(deepseek),
            patch(
                "socket.getaddrinfo", side_effect=AssertionError("unexpected network")
            ),
        ):
            try:
                os.chdir(folder)
                Path("scan.pdf").write_bytes(b"%PDF-1.7")
                Path("question.wav").write_bytes(wavefile(16000))
                sample = Path(folder) / "example.py"
                for code in re.findall(r"(?ms)^```python\n(.*?)^```", guide):
                    sample.write_text(code, encoding="utf-8")
                    runpy.run_path(str(sample), run_name="__main__")
                self.assertEqual(Path("readback.wav").read_bytes(), wavefile())
            finally:
                os.chdir(initial)
        self.assertEqual(
            requests, ["ask", "next", "detail", "search", "search", "ocr", "asr", "tts"]
        )
