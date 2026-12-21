"""Entry point: ``python -m omnivoice_edu`` or the ``omnivoice-edu`` command.

It runs front.py, which starts this module again as the GPU process (``--worker <socket>``).
"""

import logging
import signal
import sys

import uvicorn

from .config import settings


def end_with_parent() -> None:
    """This process gets SIGTERM when its parent ends, also when the parent was killed (Linux)."""
    try:
        import ctypes

        ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG, Linux
    except (OSError, AttributeError):
        pass


def worker(socket: str) -> None:
    """The GPU process, on a private socket. It ends with the front process, however that one ends."""
    end_with_parent()
    uvicorn.run("omnivoice_edu.api:app", uds=socket, log_level="info")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
    )
    if sys.argv[1:2] == ["--worker"]:
        return worker(sys.argv[2])
    from .front import make_app

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger(__name__).info(
        "Starting OmniVoice Edu on %s:%s", settings.host, settings.port
    )
    uvicorn.run(make_app(), host=settings.host, port=settings.port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
