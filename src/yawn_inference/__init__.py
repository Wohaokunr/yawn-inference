"""Public types do not import a vendor SDK or construct a client."""

from .capabilities import ModelCapabilities, model_capabilities
from .client import Client, Transport, complete
from .clients import ClientPool, ProviderUnavailableError, new_client
from .errors import InferenceError, classify_llm_error
from .model import (
    Completion,
    Delta,
    Invocation,
    Request,
    Route,
    StreamCollector,
    assistant_payload,
    collect_stream,
)
from .queue import RequestQueue
from .transport import (
    Endpoint,
    message_result,
    request_completion,
    request_params,
    response_deltas,
)
from .usage import combine_usage, usage_tokens

__all__ = [
    "Client",
    "ClientPool",
    "Completion",
    "Delta",
    "Endpoint",
    "InferenceError",
    "Invocation",
    "ModelCapabilities",
    "ProviderUnavailableError",
    "Request",
    "RequestQueue",
    "Route",
    "StreamCollector",
    "Transport",
    "assistant_payload",
    "classify_llm_error",
    "collect_stream",
    "combine_usage",
    "complete",
    "message_result",
    "model_capabilities",
    "new_client",
    "request_completion",
    "request_params",
    "response_deltas",
    "usage_tokens",
]
