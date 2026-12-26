# Voice QA: how every film session should record and check its voice

For the sessions that make films, shorts and question videos with this server. Read this before you record a line.

## The short version

1. **Record a line with `client.best(...)`.** It records 3 takes, checks each one, records up to 7 when none is clean, and writes the best take to your file.
2. **Have takes already? `client.check(takes, text, voice)`** gives the same verdict on them.
3. **`ok` is false → the line does not go into a film.** The session records again or rewords the line by itself, until `ok` is true.
4. **Nobody is asked to listen.** The server's choice is final. Never send the founder takes to compare, a "hear both" list, or a line to approve.
5. **Never process the audio** to remove a fault (no cutting, filtering, stretching). A bad take is replaced by a new take.
6. **Whisper alone is not a check.** It let through every planted noise burst, stutter and click in the test below.

## Why this exists

OmniVoice sometimes puts a short mechanical "tsch", a click or a tiny hole inside a word. Whisper and wav2vec2 are trained to understand speech in spite of noise, so they usually do not report it.

The new check asks OmniVoice itself. It hides small pieces of a take and asks the model how likely the real sound was, given the text and the voice. A "tsch" is something the model would never expect there. A small network reads those numbers together with the spectrum of the take, and gives the place and a score. **A score of 1.0 or more is a glitch.**

## How well it works

The same takes were judged by the manim checks (unchanged) and by the new check. The figures are the share of takes flagged. The glitches were planted by a program, on sentences the network was not trained on: 60 takes for each kind, and 238 ordinary takes.

| Takes | Whisper alone | manim checks that fail a take (words, sounds, clicks) | manim, every check | **New glitch check** |
|---|---|---|---|---|
| Ordinary takes (lower is better) | 0% | 5% | 38% | **4%** |
| Noise burst inside a word | 0% | 10% | 47% | **98%** |
| Broken audio tokens | 3% | 28% | 53% | **97%** |
| A piece swallowed (120–160 ms) | 25% | 42% | 72% | **90%** |
| "sh"/"ch" from another word cut in | 2% | 13% | 33% | **95%** |
| Stutter | 0% | 20% | 48% | **87%** |
| Warble | 48% | 67% | 88% | **100%** |
| Very short click | 0% | 12% | 40% | **83%** |

- When one of three takes has a planted glitch, the glitched take scores best in 0 to 3% of cases (5% for soft ticks).
- Three real glitches from finished work, a "tsch" in "five" and two clicks, were all found at the right place. The manim checks that fail a take had missed the "five".
- The word, sound and delivery checks were moved here too. On 208 takes they agreed with the manim originals on all but three, and those three were a letter-name check that has since been put back to a doubt.
- They were then improved: Whisper's short forms ("100°C", "10 m/s", "3/4", "2 + 3 = 5"), more British spellings, Hindi long and short vowels, joined words, and numbers with commas no longer fail a right take.

### What it does not hear

- **Slurred or smeared words, sounds held too long, a cut last sound.** Of the seven rejected takes that the manim checks had missed, it finds one, the "tsch". The other six are this kind of fault.
- **Soft, very short ticks:** about 7 in 10 at a line that also flags 5% of ordinary takes.
- **Other voices give more false alarms.** Share of ordinary takes flagged: `aa_en_female` 4%, `aa_en_math_male_1` 4%, `aa_hi_female` 1%, `aa_hi_male` 11%, `af_heart` 10%. A false alarm costs one more take, nothing else.
- **Hindi has fewer checks:** glitch, words, stops and broken flow. There is no sound check. Whisper also misspells Hindi, so `ok` can be false for a right take: read `heard` before you reword the line.
- The planted glitches are imitations, and few real rejected takes exist. If the founder ever reports a bad sound without being asked, keep that take with its text and the reason: it is a test for the next version.

## Recording a line

The client is one file. Load it by path, as `edu_topics/listen.py` and `edu_lessons/listen.py` already do, and call it through their `client()`:

```python
from edu_topics.listen import client

r = client().best(
    "Heat flows from hot to cold.",   # the line as the listener hears it: no bookmarks, no SSML
    "aa_en_female.wav",               # the voice file
    "out/line_03.wav",                # the best take is written here
    all_takes="cache/voice/<key>",    # optional: keeps every take as t1.wav, t2.wav ...
    speed=0.80,                       # as you use today; for letter names: voice_speed(text, 0.80)
)
if not r["ok"]:
    ...  # do not use the file. r["takes"][r["best"]]["problems"] says why
```

| Option | Default | Use |
|---|---|---|
| `speed` | 1.0 | English lines 0.80, Hindi lines 0.85, as today |
| `num_step`, `volume` | 32, 3.0 | as today; more steps did not reduce glitches in a small test |
| `takes`, `max_takes` | 3, 7 | 5 and 10 for a line that matters more |
| `ref_text` | none | the voice file's transcript, only if you already send it |
| `lexicon` | none | words of this film the voice or a check gets wrong (below) |

One sentence at a time: up to 500 characters and 45 seconds. A take costs about 1 s to check and 2 to 3 s to record and check.

## Checking takes you already have

```python
r = client().check(["t1.wav", "t2.wav", "t3.wav"], text, "aa_en_female.wav")
best = takes[r["best"]]
```

Send **all the takes of a line together**, also after recording more: the choice compares them. Use the voice the takes were made with, or the scores mean nothing. Send the take as OmniVoice made it, before music, trimming or level changes.

## Reading the answer

```json
{ "best": 1, "ok": true, "clean": false, "order": [1, 0], "checker": "0.3.0",
  "takes": [ { "ok": false, "clean": false, "glitch": 16.0, "glitch_at": 1.16, "heard": "...", "match": 1.0, "seconds": 3.5,
               "problems": [ { "check": "glitch", "what": "a glitch at 1.16 s in \"five\"", "at": 1.16, "score": 16.0, "word": "five" } ],
               "doubts": [], "odd_words": [] } ] }
```

| Field | Meaning | What to do |
|---|---|---|
| `problems` | `glitch`, `words` or `sounds`: a fault a listener would call wrong | never use the take |
| `doubts` | `delivery` (rushed, cut off, added syllable), `held`, `breaks`: weaker signs, often wrong about a good take | nothing by hand: they already count in the choice |
| `ok` | the best take has no problem | false: stop, the line is not ready |
| `clean` | no problem and no doubt | false with `ok` true: use the take, nothing to do |
| `odd_words` | words that sounded unlike their usual form | information only, nothing to do |
| `checker` | the version that judged | keep it with a cached verdict; check again when it changes |

**When `ok` is false:** read `problems`.
- `glitch`: ask again with more takes (`takes=5, max_takes=12`).
- `words` or `sounds` on the same word in every take: the voice cannot say that word. Add a `say_as`, or reword the line.
- A right word that Whisper only spells differently: add a `same_sound`.
- Still failing after 12 takes: reword the line or split it into two sentences, and record again. Repeat until `ok` is true. Never lower a limit, and never pass the line on to the founder.

### Words that need help

```python
lexicon={"say_as": {"nichrome": "nai-krome"},      # what the voice is sent; the checks keep the real word
         "same_sound": {"kaveri": "cauvery"},      # Whisper's spelling: the word the line has
         "hear_as": {"LED": "L E D"},              # how the sound check should read it
         "must_hear": {"moist": "m oɪ"}}           # sounds that must be heard
```

A word every film needs belongs in `omnivoice_edu/qa/lexicon.py` (it already has the words from `edu_topics/voice.py` and `edu_lessons/voice.py`). Add it there and run `python -m tests.test_takes`, instead of keeping a second list. Until the server's next restart, send it with `lexicon` too.

## What to change in each pipeline

| Where | Change |
|---|---|
| `edu_topics/voice.py`, `edu_lessons/voice.py` (`voice_sentence`) | Keep the cache folder, and any `pick` or `reject` already in it. Replace `transcribe`, `hear_sounds`, `hear_delivery`, `sound_problems`, `said_twice`, `breaks` and the `max(...)` choice with one `check` on all takes that are not rejected |
| `manim_voiceover/services/omnivoice.py` | Replace the single `/tts/json` call with `best`; raise when `ok` is false |
| `manim_video_generator/curriculum/maths_film.py` (`check_take`) and `maths_short.py` (where `delivery_problems` is called) | Call `check` in place of `delivery_problems`; the `what` of every problem is the list these functions return |
| `utils/grammar_voice.py` (`"delivery": vd.delivery_problems(...)`) | The same: keep the whole report of `check` with each measured take, and choose by its `best` |
| `edu_topics/film_sound.py`, `edu_lessons/film_sound.py` | They hear the finished film. Keep them, and check the raw takes with `check` before that |
| `local_folder/maths_film_scripts/retake.py` | Use `best` with `takes=5, max_takes=12` |
| `clicks_in` / `hear_clicks` | Not needed: both clicks it was written for are found by the glitch check |
| `manim_video_generator/curriculum/voice_delivery.py`, `edu_*/voice_delivery.py`, `edu_*/phonemes.py` | Do not extend them. A new rule goes into `omnivoice_edu/qa/`, so every film gets it |

`voice_sentence` then comes down to this:

```python
def judge(folder, text, voice, rejected):
    """The best take of a folder."""
    takes = [p for p in sorted(folder.glob("t*.wav")) if p.name not in rejected]
    r = client().check(takes, text, voice)
    return takes[r["best"]], r
```

**One judge.** The server decides. Do not run the old checks beside it as a second vote: all of them together flag 38% of ordinary takes. When the old choice was another take, use the server's and say nothing.

A take the founder refused earlier stays refused. That is a record, not a step: do not ask for new ones.

Do it in this order:
1. Change one pipeline and run it on one film.
2. Every line has `ok` true: change the next pipeline.
3. Keep the verdicts next to the film (`ok`, number of takes, `problems`), so a later problem can be traced.

**Films that are already finished:** run `check` on the take each line used. Record every line with a `glitch` again with `best`, and render the film again. About 4 in 100 good takes are flagged too; that only costs a new take.

## Rules

- Call the server through `client()` only. Never load Whisper, wav2vec2 or OmniVoice in your own process.
- `Unavailable` and `ListeningFailed` are errors, never "the check passed". Stop, and say so.
- **"The server … is older than /takes/check"**: the running server started before this version. It has to be restarted once, when nobody uses it: `client().holders()` is empty. Do not stop it while another session holds it.
- **Do not start a server of your own to go faster.** When callers wait, the server starts a second worker by itself and stops it when it is quiet. All sessions share the one address.
- Every take gets its own turn, so no session blocks the others. Two or three lines at a time from one session is enough.

## Where it lives

`omnivoice_edu/qa/`: `glitch.py` (the new check, weights in `glitch.npz`), `words.py`, `phonemes.py`, `delivery.py`, `lexicon.py`, `takes.py` (verdict and choice), `routes.py`. The HTTP fields are in [README.md](README.md). Tests: `python -m tests.test_takes`.
