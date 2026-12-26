"""The shared client against a small fake server: waiting, a restart under it, errors, leases. No GPU.

Run: python -m tests.test_client
"""

import base64
import io
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from omnivoice_edu import client


class _Fake:
    """A server that answers each POST with the next of ``answers`` (status, body), or cuts the line on None."""

    def __init__(self, *answers, delay=0.0, headers=None):
        fake = self
        self.answers, self.posts, self.headers = list(answers), [], headers or {}

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body):
                body = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                for k, v in fake.headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send(200, {"status": "ok", "phonemes": ["<pad>", "a"]})

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                fake.posts.append((self.path, body))
                time.sleep(delay)
                a = fake.answers.pop(0)
                if a is None:
                    self.connection.close()
                else:
                    self._send(*a)

        self.web = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.web.serve_forever, daemon=True).start()

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = client.PORT, client.LEASES, client.subprocess.run, client.time.sleep
        self.ran = []
        client.PORT, client.LEASES = str(self.web.server_port), Path(self.tmp.name)
        client.subprocess = type(
            "S", (), {"run": lambda cmd, **k: self.ran.append(cmd)}
        )
        self.take = Path(self.tmp.name) / "take.wav"
        self.take.write_bytes(b"RIFFabc")
        client._mine = client._vocabulary = None
        return self

    def __exit__(self, *a):
        import subprocess

        client._mine = client._vocabulary = None
        client.PORT, client.LEASES = self.old[:2]
        client.subprocess = subprocess
        self.web.shutdown()
        self.tmp.cleanup()


def test_words_sends_the_recording_and_its_options():
    with _Fake((200, {"text": "hi", "segments": []})) as f:
        assert client.words(f.take, language="en")["text"] == "hi"
        path, body = f.posts[0]
        assert (
            path == "/listen/words"
            and b"RIFFabc" in body
            and b'{"language": "en"}' in body
        )


def test_text_asks_for_times_only_when_wanted():
    with _Fake((200, {"text": "a"}), (200, {"text": "a", "chunks": []})) as f:
        client.text(f.take, "en")
        client.text(f.take, "en", word_times=True)
        assert b"false" in f.posts[0][1] and b"true" in f.posts[1][1]


def test_sounds_are_an_array_and_a_length():
    buf = io.BytesIO()
    np.save(buf, np.ones((2, 3), np.float32))
    with _Fake((200, buf.getvalue()), headers={"X-Samples": "640"}) as f:
        table, n = client.sounds(f.take)
        assert table.shape == (2, 3) and n == 640
        assert client.vocabulary() == ["<pad>", "a"]


def test_a_server_restarted_under_it_is_asked_again():
    with _Fake(None, None, (200, {"text": "hi"})) as f:
        client.time.sleep, sleep = (lambda s: None), client.time.sleep
        try:
            assert client.text(f.take)["text"] == "hi" and len(f.posts) == 3
        finally:
            client.time.sleep = sleep


def test_a_long_queue_is_waited_for():
    with _Fake((200, {"text": "hi"}), delay=1.5) as f:
        assert client.text(f.take)["text"] == "hi"
    assert client.WAIT >= 3600


def test_the_model_s_error_and_a_server_that_cannot_listen_are_two_things():
    with _Fake(
        (500, {"detail": "ValueError: nan"}),
        (404, {"detail": "Not Found"}),
        (503, {"detail": "full"}),
    ) as f:
        for kind, word in (
            (client.ListeningFailed, "nan"),
            (client.Unavailable, "older"),
            (client.Unavailable, "full"),
        ):
            try:
                client.words(f.take)
                raise AssertionError("no error")
            except kind as e:
                assert word in str(e)
        assert len(f.posts) == 3  # a model's error is not asked for again
    # callers that skip a check on a model's error must not skip it because the server is away
    assert not issubclass(client.Unavailable, (RuntimeError, ValueError))


def test_the_last_one_out_stops_the_server():
    with _Fake((200, {"text": "a"}), (200, {"text": "a"})) as f:
        pid = client.os.getpid()
        client.text(f.take)
        assert client.holders() == [f"listen-{pid}"]
        client.take("maths-q1")
        client._leave(pid)
        assert client.holders() == ["maths-q1"] and not f.ran
        client.drop("maths-q1")
        client.text(f.take)
        client._leave(pid)
        assert client.holders() == [] and f.ran == [
            ["systemctl", "--user", "stop", f"{client.unit()}.scope"]
        ]


def test_a_run_out_lease_holds_nothing():
    with _Fake() as f:
        client.take("crashed", hours=-1)
        assert client.holders() == [] and client.stop_if_unused() and len(f.ran) == 1


def test_a_server_that_is_up_is_not_started_again():
    with _Fake() as f:
        client.start()
        assert not f.ran


def test_check_sends_every_take_and_best_writes_the_file():
    verdict = {"best": 1, "ok": True, "takes": [{}, {}]}
    with _Fake((200, verdict)) as f, tempfile.TemporaryDirectory() as d:
        takes = [Path(d) / "a.wav", Path(d) / "b.wav"]
        [p.write_bytes(b"take " + p.name.encode()) for p in takes]
        assert client.check(takes, "Hi.", "v.wav", lexicon={"say_as": {"a": "b"}}) == verdict
        path, body = f.posts[0]
        assert path == "/takes/check" and b"take a.wav" in body and b"take b.wav" in body and b"v.wav" in body
    audio = lambda b: base64.b64encode(b).decode()  # noqa: E731
    answer = verdict | {"audio_base64": audio(b"two"), "all_audio_base64": [audio(b"one"), audio(b"two")]}
    with _Fake((200, answer)) as f, tempfile.TemporaryDirectory() as d:
        r = client.best("Hi.", "v.wav", Path(d) / "x" / "line.wav", all_takes=Path(d) / "all", speed=0.8)
        assert r == verdict and (Path(d) / "x" / "line.wav").read_bytes() == b"two"
        assert (Path(d) / "all" / "t1.wav").read_bytes() == b"one"
        sent = json.loads(f.posts[0][1])
        assert sent["speed"] == 0.8 and sent["keep_all"] and sent["ref_audio_path"] == "v.wav"


def test_a_server_without_the_new_endpoints_is_named():
    with _Fake((404, {"detail": "Not Found"})), tempfile.NamedTemporaryFile(suffix=".wav") as t:
        try:
            client.check(t.name, "Hi.", "v.wav")
            raise AssertionError("passed")
        except client.Unavailable as e:
            assert "older" in str(e)


if __name__ == "__main__":
    from tests.runner import run_tests

    run_tests(globals())
