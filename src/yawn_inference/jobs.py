"""Explicit remote Responses and Batch jobs. Polling never runs application effects."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from .capabilities import (
    BACKGROUND_MAX_TOKENS,
    BACKGROUND_MODELS,
    BACKGROUND_WINDOWS,
    BATCH_MODELS,
)
from .client import Client, Provider, service
from .clients import _finish_close
from .errors import InferenceError
from .files import FileRef, _delete, upload
from .model import Completion
from .usage import usage_tokens
from .video import VIDEO_MODEL, hosted_video, video_params

if TYPE_CHECKING:
    from sqlite3 import Connection


Window = Literal["soonest", "2h", "8h"]
_TERMINAL = {"completed", "incomplete", "failed", "cancelled", "expired"}
_BATCH_STATES = {
    "validating",
    "in_progress",
    "finalizing",
    "cancelling",
    "completed",
    "cancelled",
    "failed",
    "expired",
}
_BACKGROUND_STATES = {
    "queued",
    "in_progress",
    "completed",
    "incomplete",
    "failed",
    "cancelled",
}
_RETRYABLE = {
    "batch_expired",
    "rate_limit_exceeded",
    "server_error",
    "service_unavailable",
}


class SubmissionUnknown(InferenceError):
    """Reconcile this request identifier with the provider before any resubmission."""

    def __init__(self, job: RemoteJob) -> None:
        super().__init__("submission_unknown")
        self.reference = job.reference
        self.input_file_id = job.input_file_id
        # A confirmed identifier is enough to poll, even if parsing the response failed.
        self.job = job if job.id else None


class WaitTimeout(InferenceError):
    def __init__(self, job: RemoteJob) -> None:
        super().__init__("wait_timeout")
        self.job = job


@dataclass(frozen=True, slots=True)
class BatchItem:
    id: str
    text: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class JobItem:
    id: str
    result: Completion | None = None
    error: str = ""

    @property
    def retryable(self) -> bool:
        return self.result is None and self.error in _RETRYABLE


@dataclass(frozen=True, slots=True)
class RemoteJob:
    id: str
    owner: str = field(repr=False)
    model: str
    max_output_tokens: int
    reference: str
    status: str
    window: str
    identity: str = field(default="", repr=False, kw_only=True)
    video_id: str = ""
    input_file_id: str = ""
    _manifest: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    items: tuple[JobItem, ...] = field(default=(), repr=False)
    error: str = ""

    @property
    def batch(self) -> bool:
        return bool(self._manifest)

    @property
    def terminal(self) -> bool:
        return self.status in _TERMINAL

    @property
    def result(self) -> Completion | None:
        return self.items[0].result if not self.batch and self.items else None

    def dumps(self) -> str:
        """Data for a trusted store. No prompt, model output, callback or credential."""
        return json.dumps(
            {
                "version": 2,
                "identity": self.identity,
                "id": self.id,
                "owner": self.owner,
                "model": self.model,
                "max_output_tokens": self.max_output_tokens,
                "reference": self.reference,
                "window": self.window,
                "last_status": self.status,
                "video_id": self.video_id,
                "input_file_id": self.input_file_id,
                "manifest": self._manifest,
            },
            separators=(",", ":"),
        )

    @classmethod
    def load(
        cls,
        record: str,
        *,
        owner: str,
        output_budget: int,
        original: Provider | None = None,
    ) -> RemoteJob:
        """Require a fresh aggregate output allowance. Always re-query the remote state."""
        try:
            data = json.loads(record)
            if (
                not isinstance(data, dict)
                or type(version := data.pop("version", None)) is not int
                or version not in (1, 2)
            ):
                raise InferenceError("invalid_job")
            if not owner or data.get("owner") != owner:
                raise InferenceError("wrong_owner")
            if version == 1:
                if (
                    original is None
                    or original.platform != "openai"
                    or not original._official
                ):
                    raise InferenceError("original_provider_required")
                original.require_owner(owner)
                data["identity"] = original.identity
            manifest = tuple((k, v) for k, v in data.pop("manifest"))
            data.pop("last_status")
            if "items" in data or "error" in data:
                raise InferenceError("invalid_job")
            job = cls(**data, status="unknown", _manifest=manifest)
            _validate(job)
        except (KeyError, TypeError, ValueError):
            raise InferenceError("invalid_job") from None
        if (
            type(output_budget) != int
            or job.max_output_tokens * max(len(manifest), 1) > output_budget
        ):
            raise InferenceError("budget")
        return job

    def _check(self, client: Client) -> None:
        client.provider.require_owner(self.owner)
        client.provider._check_identity(self.identity)
        if client.provider.platform != "openai":
            raise InferenceError("unsupported_provider")
        _validate(self)

    async def poll(self, provider: Provider | Client) -> RemoteJob:
        """Get a fresh status and fetch terminal results. A GET failure is not a cancellation."""
        async with service(provider) as client:
            self._check(client)
            sdk = client._sdk()
            if self.batch:
                row = await client._do(lambda: sdk.batches.retrieve(self.id), read=True)
            else:
                row = await client._do(
                    lambda: sdk.responses.retrieve(self.id), read=True
                )
            return await _state(client, self, row)

    async def wait(
        self, provider: Provider | Client, *, timeout: float = 300
    ) -> RemoteJob:
        """A local timeout leaves the remote job running. WaitTimeout.job holds the last observation."""
        from anyio import fail_after

        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid timeout")
        current = self
        async with service(provider) as client:
            self._check(client)
            await client._authorize_service()
            delay = 0.5
            try:
                with fail_after(timeout):
                    while not current.terminal:
                        current = await current.poll(client)
                        if not current.terminal:
                            await asyncio.sleep(delay)
                            delay = min(delay * 2, 10)
            except TimeoutError:
                raise WaitTimeout(current) from None
        return current

    async def cancel(self, provider: Provider | Client) -> RemoteJob:
        async with service(provider) as client:
            self._check(client)
            if self.terminal:
                await client._authorize_service()
                return self
            sdk = client._sdk()
            if self.batch:
                row = await client._do(lambda: sdk.batches.cancel(self.id))
            else:
                row = await client._do(lambda: sdk.responses.cancel(self.id))
            return await _state(client, self, row)

    async def retry_failed(
        self, provider: Provider | Client, items: Sequence[BatchItem]
    ) -> RemoteJob:
        """Explicit selection of confirmed transient failures, with unchanged inputs."""
        if not self.batch or not self.terminal or not items:
            raise InferenceError("retry_not_allowed")
        allowed = {item.id for item in self.items if item.retryable}
        original = dict(self._manifest)
        if any(i.id not in allowed or _digest(i.text) != original[i.id] for i in items):
            raise InferenceError("retry_not_allowed")
        async with service(provider) as client:
            self._check(client)
            return await submit_batch(
                client,
                items,
                model=self.model,
                max_output_tokens=self.max_output_tokens,
            )

    async def consume(
        self,
        provider: Provider | Client,
        db: Connection,
        apply: Callable[[Connection, JobItem], None],
    ) -> tuple[str, ...]:
        """Commit local effects and receipts in one SQLite transaction. Use an outbox for external sends."""
        if not self.terminal or db.in_transaction:
            raise InferenceError("expected_terminal_and_idle_database")
        async with service(provider) as client:
            self._check(client)
            await client._authorize_service()
        changed = []
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute("""CREATE TABLE IF NOT EXISTS yawn_receipts(
                owner TEXT, job TEXT, item TEXT, usage TEXT NOT NULL,
                PRIMARY KEY(owner,job,item))""")
            for item in self.items:
                if item.result is None:
                    continue
                cursor = db.execute(
                    """INSERT OR IGNORE INTO yawn_receipts
                       SELECT ?,?,?,? WHERE NOT EXISTS (
                       SELECT 1 FROM yawn_receipts WHERE owner=? AND job=? AND item=?)""",
                    (
                        self.owner,
                        self.identity + ":" + self.id,
                        item.id,
                        json.dumps(item.result.usage),
                        self.owner,
                        self.id if client.provider._official else "",
                        item.id,
                    ),
                )
                if cursor.rowcount == 1:
                    if item.result.outcome == "success":
                        effect: object = apply(db, item)
                        if inspect.isawaitable(effect):
                            if inspect.iscoroutine(effect):
                                effect.close()
                            raise TypeError("Expected a synchronous SQLite callback")
                    changed.append(item.id)
            db.execute("COMMIT")
        finally:
            if db.in_transaction:
                db.execute("ROLLBACK")
        return tuple(changed)


def _digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def _validate(job: RemoteJob, *, submitting: bool = False) -> None:
    if (
        not job.owner
        or not re.fullmatch(r"[0-9a-f]{64}", job.identity)
        or job.model not in (BATCH_MODELS if job.batch else BACKGROUND_MODELS)
        or type(job.max_output_tokens) != int
        or not 1 <= job.max_output_tokens <= BACKGROUND_MAX_TOKENS
        or not re.fullmatch(r"[0-9a-f]{32}", job.reference)
        or not re.fullmatch(r"[a-zA-Z0-9_-]{0,256}", job.video_id)
        or not re.fullmatch(r"[a-zA-Z0-9_-]{0,256}", job.input_file_id)
        or (
            not submitting
            and (
                not re.fullmatch(r"(batch|resp)_[a-zA-Z0-9_-]+", job.id)
                or job.batch != job.id.startswith("batch_")
                or job.batch != bool(job.input_file_id)
            )
        )
        or (job.batch and (job.window != "24h" or job.video_id))
        or (not job.batch and job.window not in BACKGROUND_WINDOWS)
        or (job.video_id and job.model != VIDEO_MODEL)
        or len(job._manifest) > 50000
        or len(dict(job._manifest)) != len(job._manifest)
        or any(
            not isinstance(k, str)
            or not k.strip()
            or not re.fullmatch(r"[0-9a-f]{64}", v)
            for k, v in job._manifest
        )
    ):
        raise InferenceError("invalid_job")


async def _submit(
    client: Client, job: RemoteJob, send: Callable[[], Awaitable[Any]]
) -> RemoteJob:
    _validate(job, submitting=True)
    try:
        raw = await client._do(send)
    except InferenceError as exc:
        if exc.kind in {"connection", "timeout", "server", "unknown"}:
            raise SubmissionUnknown(job) from None
        raise
    ident = getattr(raw, "id", None)
    if not isinstance(ident, str) or not ident:
        raise SubmissionUnknown(job)
    pending = replace(job, id=ident)
    try:
        _validate(pending)
    except InferenceError:
        raise SubmissionUnknown(job) from None
    try:
        return await _state(client, pending, raw)
    except InferenceError as exc:
        raise SubmissionUnknown(pending) from exc


async def background(
    provider: Provider | Client,
    text: str,
    *,
    model: str = VIDEO_MODEL,
    video: FileRef | None = None,
    window: Window = "soonest",
    max_output_tokens: int = 2048,
    reference: str | None = None,
) -> RemoteJob:
    """Explicitly opt into temporary server retention. The supplied video must remain available."""
    if not text.strip() or window not in BACKGROUND_WINDOWS:
        raise InferenceError("invalid_job")
    async with service(provider) as client:
        p = client.provider
        p.require_owner(p.owner)
        reference = uuid4().hex if reference is None else reference
        job = RemoteJob(
            "",
            p.owner,
            model,
            max_output_tokens,
            reference,
            "unknown",
            window,
            video.id if video else "",
            identity=p.identity,
        )
        params = (
            video_params(p, video, text, max_output_tokens)
            if video
            else {
                "model": model,
                "input": text,
                "store": False,
                "max_output_tokens": max_output_tokens,
            }
        )
        params.update(
            background=True,
            stream=False,
            metadata={"yawn_reference": reference},
            extra_headers={"X-Client-Request-Id": reference},
        )
        if window != "soonest":
            params.update(
                background_options={"completion_window": window}, service_tier="default"
            )
        sdk = client._sdk()
        return await _submit(client, job, lambda: sdk.responses.create(**params))


async def submit_batch(
    provider: Provider | Client,
    items: Sequence[BatchItem],
    *,
    model: str = "gpt-6-luna",
    max_output_tokens: int = 1024,
    reference: str | None = None,
) -> RemoteJob:
    """Submit independent text requests to the official 24-hour Batch endpoint."""
    async with service(provider) as client:
        p = client.provider
        p.require_owner(p.owner)
        sdk = client._sdk()
        if not 1 <= len(items) <= 50000:
            raise InferenceError("invalid_batch_size")
        manifest: dict[str, str] = {}
        data = bytearray()
        for entry in items:
            if not entry.id.strip() or entry.id in manifest or not entry.text.strip():
                raise InferenceError("invalid_batch_item")
            manifest[entry.id] = _digest(entry.text)
            body = {
                "model": model,
                "input": entry.text,
                "max_output_tokens": max_output_tokens,
                "store": False,
            }
            row = {
                "method": "POST",
                "url": "/v1/responses",
                "custom_id": entry.id,
                "body": body,
            }
            data.extend(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()
            )
            data.append(10)
            if len(data) > 200_000_000:
                raise InferenceError("invalid_batch_size")
        reference = uuid4().hex if reference is None else reference
        job = RemoteJob(
            "",
            p.owner,
            model,
            max_output_tokens,
            reference,
            "unknown",
            "24h",
            _manifest=tuple(manifest.items()),
            identity=p.identity,
        )
        _validate(job, submitting=True)
        file = await upload(
            client,
            bytes(data),
            name="requests.jsonl",
            purpose="batch",
            expires_after=172800,
        )
        del data
        try:
            return await _submit(
                client,
                replace(job, input_file_id=file.id),
                lambda: sdk.batches.create(
                    input_file_id=file.id,
                    endpoint="/v1/responses",
                    completion_window="24h",
                    metadata={"yawn_reference": reference},
                    extra_headers={"X-Client-Request-Id": reference},
                    output_expires_after={"anchor": "created_at", "seconds": 172800},
                ),
            )
        except InferenceError as exc:
            if exc.kind in {
                "auth",
                "quota",
                "rate_limited",
                "bad_request",
                "context_length",
                "revoked",
            }:
                await _finish_close(_delete(client, file, cleanup=True))
            raise


def _batch_item(raw: dict[str, Any], model: str) -> JobItem:
    from openai.types.responses import Response

    from .openai import response_completion

    ident = raw["custom_id"]
    err = raw.get("error")
    response = raw.get("response")
    if err is not None:
        if response is not None or not isinstance(err, dict):
            raise InferenceError("invalid_batch_output")
        code = err.get("code")
        return JobItem(ident, error=code if isinstance(code, str) else "unknown")
    if not isinstance(response, dict) or not isinstance(response.get("body"), dict):
        raise InferenceError("invalid_batch_output")
    body = response["body"]
    if response.get("status_code") != 200 or body.get("status") == "failed":
        detail = body.get("error")
        code = detail.get("code") if isinstance(detail, dict) else None
        counts = usage_tokens(body)
        partial = Completion(finish="failed", usage=counts) if counts else None
        return JobItem(ident, partial, code if isinstance(code, str) else "unknown")
    if body.get("status") not in {"completed", "incomplete"} or not _matches(
        body.get("model"), model
    ):
        raise InferenceError("invalid_batch_output")
    try:
        value = Response.model_validate(body)
    except ValueError:
        raise InferenceError("invalid_batch_output") from None
    result = response_completion(value, usage_tokens(value))
    if result.calls or result.lookup:
        raise InferenceError("unexpected_tool")
    return JobItem(ident, result, result.outcome if result.outcome != "success" else "")


async def _results(client: Client, job: RemoteJob, raw: Any) -> tuple[JobItem, ...]:
    available = dict(job._manifest)
    finished: dict[str, JobItem] = {}

    async def read(file_id: str) -> None:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", file_id):
            raise InferenceError("invalid_file")
        files = client._sdk().files.with_streaming_response
        async with files.content(file_id) as response:
            async for line in response.iter_lines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    raise InferenceError("invalid_batch_output") from None
                if (
                    not isinstance(item, dict)
                    or not isinstance(ident := item.get("custom_id"), str)
                    or ident not in available
                    or ident in finished
                ):
                    raise InferenceError("invalid_batch_id")
                finished[ident] = _batch_item(item, job.model)

    for file_id in (raw.output_file_id, raw.error_file_id):
        if file_id:
            await client._do(lambda file_id=file_id: read(file_id))
    return tuple(finished.get(key, JobItem(key, error="unknown")) for key in available)


def _matches(value: object, model: str) -> bool:
    return isinstance(value, str) and (value == model or value.startswith(model + "-"))


async def _state(client: Client, job: RemoteJob, raw: Any) -> RemoteJob:
    _validate(job)
    if (
        getattr(raw, "id", None) != job.id
        or not isinstance(getattr(raw, "metadata", None), dict)
        or raw.metadata.get("yawn_reference") != job.reference
        or getattr(raw, "status", None)
        not in (_BATCH_STATES if job.batch else _BACKGROUND_STATES)
    ):
        raise InferenceError("invalid_job_response")
    await client._authorize_service()
    status = raw.status
    job = replace(job, status=status, items=())
    if job.batch:
        if raw.input_file_id != job.input_file_id or raw.endpoint != "/v1/responses":
            raise InferenceError("invalid_job_response")
        if job.terminal:
            items = await _results(client, job, raw)
            await client._authorize_service()
            return replace(
                job, items=items, error=status if status != "completed" else ""
            )
        return job
    if not _matches(raw.model, job.model):
        raise InferenceError("invalid_job_response")
    if status == "completed":
        from .openai import response_completion

        result = (
            hosted_video(raw, job.video_id)
            if job.video_id
            else response_completion(raw, usage_tokens(raw))
        )
        if result.calls or result.lookup:
            raise InferenceError("unexpected_tool")
        return replace(job, items=(JobItem(job.id, result),))
    if job.terminal:
        error = getattr(raw.error, "code", "") or status
        partial = Completion(finish=status, usage=usage_tokens(raw))
        return replace(job, error=error, items=(JobItem(job.id, partial, error),))
    return job
