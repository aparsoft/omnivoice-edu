"""Listening: one Whisper and one phoneme model, shared by every program on the machine.

``whisper.py``  what was said, and when each word starts
``sounds.py``   which sounds were made (phonemes)
``routes.py``   the HTTP endpoints, ``/listen/...``

Every function here that touches a model must be called through ``turns.run``.
"""
