# lecture_buddy

When a streamed lecture goes quiet after "so, can anyone tell me why...?", press Enter. lecture_buddy listens back over the last 45 seconds, reads the slide, and drafts a reply you can check and send.

```
QUESTION  Why do we use non-blocking assignments in always_ff?
ANSWER    So every register samples its old inputs at the clock edge, whatever order the lines are in.
WHY       Blocking assignments update immediately, so a later line would see the new value and a pipeline stage could vanish.
```

*An example of the output format.*

## How it works

```
system audio -> ring buffer (last 45 s, in memory) --Enter--> Whisper -> transcript --+
screen ------------------------------------------- --Enter--> cropped JPEG of slide --+-> Claude -> draft
```

- **Manual by design.** Audio stays in memory and nothing is sent until you press. It never posts to chat.
- **Clean audio.** It records the Mac's own output through a virtual device, not the microphone.
- **It keeps listening for 2 seconds after the press**, to catch the end of the question.
- **It is told not to guess.** If the question is unclear the draft says so. The WHY line is there so you can catch a wrong answer before you send it.

## Set up (macOS)

1. `pip install -r requirements.txt`
2. `brew install --cask blackhole-2ch`, then restart.
3. In Audio MIDI Setup, click **+** and choose **Create Multi-Output Device**. Tick your headphones and BlackHole 2ch. Make the headphones the primary device and turn on Drift Correction for BlackHole.
4. In Sound settings, pick that device as the output. You still hear everything as normal.
5. Allow your terminal under **Privacy & Security > Screen Recording**, then quit and reopen it.
6. Set `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in your shell.

## Use

```
python lecture_buddy.py --meter    # does the bar move when the stream plays?
python lecture_buddy.py --snap     # can you read the slide in snap-1.jpg?
python lecture_buddy.py            # go
```

| `-m` | Model | |
|---|---|---|
| `fast` | Claude Haiku 5.5 | quickest |
| `good` | Claude Sonnet 5.6 | default |
| `better` | Claude Opus 5.6 | slower |
| `best` | Claude Fable 5.2 | slowest |

Two settings at the top of `lecture_buddy.py` matter more than the model:

- `JARGON_HINT`: the course's own vocabulary. Whisper gets technical terms wrong without it.
- `REGIONS`: crop to the video player, so the slide is sent at a readable size.

For a faster transcript, set `STT_BASE_URL`, `STT_MODEL` and `STT_API_KEY` to another Whisper-compatible service.

## Limits

- Whisper sometimes invents a sensible-sounding sentence from unclear audio, and the model will then answer that. Read the WHY line.
- For joining in with an ungraded lecture chat. Not for quizzes, homework or exams.
- Check that the lecturer is fine with their audio being transcribed.

`python -m pytest` tests everything that needs no sound card, screen or API key.

Built with Claude as a coding assistant.
