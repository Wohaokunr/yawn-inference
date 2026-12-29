"""Public types do not import a vendor SDK or construct a client."""

from .client import Client, Transport
from .clients import ClientPool, ProviderUnavailableError, new_client
from .errors import InferenceError, classify_llm_error
from .model import Completion, Delta, Invocation, Request, Route, StreamCollector
from .transport import message_result, request_completion, response_deltas
from .usage import usage_tokens

__all__ = [
    "Client",
    "Transport",
    "ClientPool",
    "ProviderUnavailableError",
    "new_client",
    "InferenceError",
    "classify_llm_error",
    "Completion",
    "Delta",
    "Invocation",
    "Request",
    "Route",
    "StreamCollector",
    "message_result",
    "request_completion",
    "response_deltas",
    "usage_tokens",
]
