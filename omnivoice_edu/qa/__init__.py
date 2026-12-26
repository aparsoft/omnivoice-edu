"""Judging takes: is this recording of this line fit for a film, and which of several takes is the best one?

* ``glitch.py``    the mechanical "tsch", clicks, holes and stutters inside a word, found with OmniVoice's own ear;
* ``words.py``     Whisper's text against the line;
* ``phonemes.py``  the sounds heard against the sounds of the line;
* ``delivery.py``  how it is spoken: added syllables, rushed words, cut-off words;
* ``takes.py``     one report per take, and the choice between takes;
* ``routes.py``    ``POST /takes/check`` and ``POST /tts/best``.
"""
