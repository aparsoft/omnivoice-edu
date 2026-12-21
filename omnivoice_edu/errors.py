"""Errors raised by the synthesis engine.

The engine stays independent of the web framework: it raises these, and the
API layer turns them into HTTP responses with the matching status code.
"""


class TTSError(Exception):
    """Base error; ``status_code`` is the HTTP status the API should return."""

    status_code = 500


class InvalidRequest(TTSError):
    """The request cannot be synthesized as given (HTTP 400)."""

    status_code = 400


class ModelNotReady(TTSError):
    """The model is not loaded yet (HTTP 503)."""

    status_code = 503


class NotAvailable(TTSError):
    """This server was installed without the listening models (HTTP 501)."""

    status_code = 501


class GpuBusy(TTSError):
    """Another program kept the GPU's memory full for too long (HTTP 503)."""

    status_code = 503


class GpuLost(TTSError):
    """CUDA fails on every call of this process now; only a new process can use the GPU (HTTP 503, see front.py)."""

    status_code = 503


class ListeningFailed(TTSError):
    """A listening model failed on this recording; the message is the model's own (HTTP 500)."""


class CallerGone(TTSError):
    """The caller closed the connection while waiting in the queue (nobody reads this answer)."""

    status_code = 499
