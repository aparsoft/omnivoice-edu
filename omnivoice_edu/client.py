"""The one way any program on this machine listens to a recording.

Never load Whisper or a phoneme model in your own process. Ask the shared server:

    from omnivoice_edu import client           # or load this file by its path: it needs only ``requests``

    client.words("take.wav")                   # what was said, with the time of every word (stable-ts)
    client.text("take.wav", "en")              # what was said (transformers pipeline), word_times=True for times too
    table, samples = client.sounds("take.wav") # log-probabilities, 20 ms frames x phonemes (NumPy)
    client.vocabulary()                        # the phoneme of each column of that table

    client.best("Heat flows from hot to cold.", "narrator.wav", "line.wav", speed=0.8)   # record, judge, keep the best
    client.check(["t1.wav", "t2.wav"], "Heat flows from hot to cold.", "narrator.wav")   # judge takes you have

A call starts the server if it is down, waits its turn in the server's queue (up to ``WAIT`` seconds), and asks again
if the server was restarted under it. It never falls back to another model: it answers, or it raises.

While a program uses the server it holds a *lease*, a small file that says so. The last one to leave stops the server.
``start``, ``take``, ``drop`` and ``stop_if_unused`` are there for programs that use the voice as well.
"""

from __future__ import annotations

import atexit
import base64
import fcntl
import io
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import requests

ROOT = Path(__file__).resolve().parents[1]  # the OmniVoice repository
PORT = os.environ.get("EDU_OMNIVOICE_PORT", "8446")
LEASES = Path(
    os.environ.get("EDU_VOICE_LEASES")
    or Path.home() / ".cache/edu_lessons/voice_leases"
)
WAIT = 3600.0  # s a request may wait in the queue
START_WAIT = 300.0  # s the server may take to come up
TRIES = 5
LEASE_HOURS = 2.0
MEMORY = "12G"


class Unavailable(ConnectionError):
    """The server could not be reached or started. Not a verdict on the recording: stop, never skip the check."""


class ListeningFailed(RuntimeError):
    """The server heard the recording and its model failed on it; the message is the model's own."""


# ── the server ────────────────────────────────────────────────────────────────────────────────────────────────
def url() -> str:
    return f"http://localhost:{PORT}"


def unit() -> str:
    return f"claude-omnivoice-edu-lessons-{PORT}"


def _headers() -> dict:
    key = os.environ.get("OMNIVOICE_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def health() -> Optional[dict]:
    """The server's own report, None when it is not answering."""
    try:
        r = requests.get(f"{url()}/health", timeout=10)
        return r.json() if r.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def start(wait: float = START_WAIT) -> None:
    """Start the server in its own capped scope, unless it is up. Safe when several programs ask at once."""
    if health():
        return
    LEASES.mkdir(parents=True, exist_ok=True)
    with open(LEASES / f"{PORT}.starting", "w") as lock:
        fcntl.flock(
            lock, fcntl.LOCK_EX
        )  # the second caller waits here, then finds the server up
        if health():
            return
        subprocess.run(
            ["systemctl", "--user", "reset-failed", f"{unit()}.scope"],
            capture_output=True,
        )
        with open(f"/tmp/{unit()}.log", "a") as log:
            job = subprocess.Popen(
                [
                    "systemd-run", "--user", "--scope", f"--unit={unit()}",
                    "-p", f"MemoryMax={MEMORY}", "-p", "MemorySwapMax=0",
                    "--setenv", f"OMNIVOICE_PORT={PORT}", "--setenv", "OMNIVOICE_HOST=127.0.0.1",
                    str(ROOT / ".venv/bin/omnivoice-edu"),
                ],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
            )  # fmt: skip
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if health():
                return
            if job.poll() is not None:
                break
            time.sleep(2)
    raise Unavailable(
        f"The voice and listening server did not come up on {url()}: see /tmp/{unit()}.log"
    )


# ── leases: who is using it ───────────────────────────────────────────────────────────────────────────────────
def _lease(holder: str) -> Path:
    return LEASES / str(PORT) / f"{holder}.json"


def take(holder: str, hours: float = LEASE_HOURS) -> None:
    path = _lease(holder)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    tmp = path.with_name(f".{holder}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(
            {
                "holder": holder,
                "taken": datetime.fromtimestamp(now).isoformat(timespec="seconds"),
                "until": now + hours * 3600,
                "pid": os.getpid(),
            }
        )
    )
    os.replace(tmp, path)


def drop(holder: str) -> None:
    _lease(holder).unlink(missing_ok=True)


def holders() -> list[str]:
    """Everyone whose lease has not run out."""
    out = []
    for path in sorted((LEASES / str(PORT)).glob("*.json")):
        try:
            if float(json.loads(path.read_text())["until"]) > time.time():
                out.append(path.stem)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def stop_if_unused() -> bool:
    if holders():
        return False
    subprocess.run(
        ["systemctl", "--user", "stop", f"{unit()}.scope"], capture_output=True
    )
    return True


_mine: Optional[tuple[int, float]] = None  # (pid, when the lease was last renewed)


def _hold() -> None:
    """This process's own lease, taken at its first call and given up when it ends."""
    global _mine
    pid = os.getpid()
    if _mine is None or _mine[0] != pid:  # also after a fork: the child holds its own
        atexit.register(_leave, pid)
    elif time.monotonic() - _mine[1] < 600:
        return
    take(f"listen-{pid}")
    _mine = (pid, time.monotonic())


def _leave(pid: int) -> None:
    global _mine
    if _mine and _mine[0] == pid == os.getpid():
        _mine = None
        drop(f"listen-{pid}")
        stop_if_unused()


# ── listening ─────────────────────────────────────────────────────────────────────────────────────────────────
def _ask(route: str, what: str, **body: Any) -> requests.Response:
    """POST to the server, started when it is down and asked again when it was restarted under us."""
    last: Any = None
    for n in range(TRIES):
        _hold()
        start()
        try:
            r = requests.post(
                f"{url()}{route}", headers=_headers(), timeout=(10, WAIT), **body
            )
        except (
            requests.ConnectionError
        ) as e:  # stopped or restarted under us: start it, ask again
            last = e
            time.sleep(min(2.0 * (n + 1), 10))
            continue
        except requests.Timeout as e:
            raise Unavailable(
                f"No answer from {url()} in {WAIT:.0f} s for {what}"
            ) from e
        if r.status_code == 200:
            return r
        try:
            detail = r.json().get("detail", "")
        except ValueError:
            detail = r.text[:300]
        if r.status_code == 404:
            raise Unavailable(
                f"The server on {url()} is older than {route}: restart it when `holders()` is empty"
            )
        if r.status_code in (401, 501, 503):
            raise Unavailable(f"{url()} cannot listen now ({r.status_code}): {detail}")
        raise ListeningFailed(f"{what}: {detail}")
    raise Unavailable(f"Lost the server on {url()} {TRIES} times: {last}")


def _post(
    what: str, path: os.PathLike | str, data: Optional[dict] = None
) -> requests.Response:
    path = Path(path)
    files = {"audio": (path.name, path.read_bytes())}
    return _ask(f"/listen/{what}", path.name, files=files, data=data or {})


def words(path, model: Optional[str] = None, **options) -> dict:
    """``{"text", "language", "segments"}`` of stable-ts; ``options`` are its transcribe options (``language="en"``)."""
    data = {"options": json.dumps(options), **({"model": model} if model else {})}
    return _post("words", path, data).json()


def text(path, language: Optional[str] = None, word_times: bool = False) -> dict:
    """``{"text"}``, and with ``word_times`` also ``"chunks": [{"text", "timestamp": [start, end]}]``."""
    data = {
        "word_times": str(word_times).lower(),
        **({"language": language} if language else {}),
    }
    return _post("text", path, data).json()


def sounds(path):
    """(log-probabilities as a NumPy array, frames x phonemes; the number of 16 kHz samples heard)."""
    import numpy as np

    r = _post("sounds", path)
    return np.load(io.BytesIO(r.content), allow_pickle=False), int(
        r.headers["X-Samples"]
    )


_vocabulary: Optional[list[str]] = None


def vocabulary() -> list[str]:
    global _vocabulary
    if _vocabulary is None:
        _hold()
        start()
        r = requests.get(
            f"{url()}/listen/sounds/vocabulary", headers=_headers(), timeout=60
        )
        r.raise_for_status()
        _vocabulary = r.json()["phonemes"]
    return _vocabulary


# ── takes: is this recording good, which one is the best ──────────────────────────────────────────────────────
def check(takes, text: str, voice: str, ref_text: Optional[str] = None, lexicon: Optional[dict] = None) -> dict:
    """Judge one take, or several takes of the same line: ``{"best", "ok", "clean", "order", "takes": [report, ...]}``.

    ``text`` is the line as the listener should hear it, ``voice`` the voice file the takes were made with
    (``"aa_en_female.wav"``). ``best`` and ``order`` are places in ``takes``. ``ok`` false: even the best take has a
    fault, so record new ones."""
    paths = [Path(takes)] if isinstance(takes, (str, os.PathLike)) else [Path(p) for p in takes]
    if not paths:
        raise ValueError("No takes to check")
    data = {"text": text, "ref_audio_path": voice, "lexicon": json.dumps(lexicon or {})}
    if ref_text:
        data["ref_text"] = ref_text
    files = [("audio", (p.name, p.read_bytes())) for p in paths]
    return _ask("/takes/check", f"{len(paths)} takes of {text[:60]!r}", files=files, data=data).json()


def best(text: str, voice: str, out, all_takes=None, **options) -> dict:
    """Record takes of a line until one is good, and write the best one to ``out`` (WAV). Returns what ``check`` returns.

    ``options``: ``speed``, ``num_step``, ``volume``, ``ref_text``, ``takes`` (3), ``max_takes`` (7), ``lexicon``.
    ``all_takes``: a folder that gets every take as ``t1.wav``, ``t2.wav`` ..."""
    body = {"text": text, "ref_audio_path": voice, "keep_all": all_takes is not None, **options}
    answer = _ask("/tts/best", repr(text[:60]), json=body).json()
    _write(Path(out), answer.pop("audio_base64"))
    for n, wav in enumerate(answer.pop("all_audio_base64", []), 1):
        _write(Path(all_takes) / f"t{n}.wav", wav)
    return answer


def _write(path: Path, audio: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(base64.b64decode(audio))
    part.replace(path)
