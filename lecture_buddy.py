"""lecture_buddy: press Enter when the lecturer asks a question, get a draft answer.

It keeps the last stretch of the lecture's audio in memory. On a press it transcribes that
audio with Whisper, takes a picture of the slides, and asks Claude for a short reply to read,
check and send yourself. Nothing runs, and nothing leaves the machine, until you press.
"""
import argparse
import base64
import io
import os
import sys
import threading
import time
import wave

import numpy as np

# ---- settings ---------------------------------------------------------------
# Course vocabulary. Whisper mangles technical terms without it, so this matters
# more than which model you pick.
JARGON_HINT = "SystemVerilog, always_ff, always_comb, flip-flop, FPGA, Vivado, AXI, setup and hold time"

# Screen areas to send, in pixels. Crop tightly to the video player: a whole screen gets
# scaled down until the notation on the slide is unreadable. Empty means the whole screen.
REGIONS = [
    # {"left": 0, "top": 120, "width": 1280, "height": 720},     # video player
]

INPUT_DEVICE = "BlackHole"       # any input device whose name contains this
WINDOW_SECONDS = 45              # how much audio to look back over
TAIL_SECONDS = 2.0               # keep listening this long after the press
STT_MODEL = os.environ.get("STT_MODEL", "whisper-1")
STT_BASE_URL = os.environ.get("STT_BASE_URL")    # point at another Whisper-compatible service

MODELS = {
    "fast": "claude-haiku-5-5",
    "good": "claude-sonnet-5-6",
    "better": "claude-opus-5-6",
    "best": "claude-fable-5-2",
}
# -----------------------------------------------------------------------------

RATE = 16_000
MAX_IMAGE_SIDE = 1568

PROMPT = """You are helping a student take part in a live lecture. The lecturer has just asked the \
audience something. Below is an automatic transcript of the last {seconds} seconds, which may contain \
mis-heard words, and usually a picture of the current slide.

Find the most recent question put to the audience and draft a reply for the lecture chat.

Answer in exactly this form:
QUESTION: the question as you understand it
ANSWER: one or two plain sentences, ready for chat
WHY: the reasoning in one or two sentences, so the student can check it

If there is no clear question, or the transcript is too garbled to be sure, write "unclear" after \
QUESTION and say what is missing after WHY. Do not guess.

Terms used in this course: {jargon}

TRANSCRIPT:
{transcript}"""


class RingBuffer:
    """The last `seconds` of mono audio. Written by the audio thread, read by the main one."""

    def __init__(self, seconds, rate=RATE):
        self.data = np.zeros(int(seconds * rate), dtype=np.float32)
        self.pos = self.filled = 0
        self.lock = threading.Lock()

    def write(self, block):
        block = np.asarray(block, dtype=np.float32)[-len(self.data):]
        with self.lock:
            first = min(len(block), len(self.data) - self.pos)
            self.data[self.pos:self.pos + first] = block[:first]
            self.data[:len(block) - first] = block[first:]
            self.pos = (self.pos + len(block)) % len(self.data)
            self.filled = min(self.filled + len(block), len(self.data))

    def read(self):
        with self.lock:
            return np.roll(self.data, -self.pos)[len(self.data) - self.filled:].copy()


def level(audio):
    """Loudness in dBFS. Digital silence is -120."""
    return 20 * np.log10(max(float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0, 1e-6))


def bar(db, width=40):
    n = int(np.clip((db + 60) / 60, 0, 1) * width)
    return "#" * n + "." * (width - n)


def to_wav(audio, rate=RATE):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return out.getvalue()


def parse_reply(text):
    """Split the reply into its three labelled parts. Unlabelled text counts as the answer."""
    parts, current = {"QUESTION": "", "ANSWER": "", "WHY": ""}, "ANSWER"
    for line in text.splitlines():
        head, colon, rest = line.partition(":")
        if colon and head.strip().strip("*").upper() in parts:
            current, line = head.strip().strip("*").upper(), rest.lstrip("* ")
        parts[current] = f"{parts[current]} {line.strip()}".strip()
    return parts


def find_device(name):
    import sounddevice as sd
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and name.lower() in d["name"].lower():
            return i
    names = "\n  ".join(d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0)
    sys.exit(f"No input device matching '{name}'. Inputs on this machine:\n  {names}\nSee 'Set up' in README.md.")


def listen(buffer, device):
    import sounddevice as sd
    return sd.InputStream(device=device, samplerate=RATE, channels=1, dtype="float32",
                          callback=lambda data, frames, when, status: buffer.write(data[:, 0]))


def grab_screens():
    """JPEG bytes of each region."""
    import mss
    from PIL import Image
    shots = []
    with mss.mss() as cam:
        for area in REGIONS or [cam.monitors[1]]:
            raw = cam.grab(area)
            img = Image.frombytes("RGB", raw.size, raw.rgb)
            img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            out = io.BytesIO()
            img.save(out, "JPEG", quality=85)
            shots.append(out.getvalue())
    return shots


def transcribe(audio, client=None):
    if client is None:
        from openai import OpenAI
        client = OpenAI(base_url=STT_BASE_URL, api_key=os.environ.get("STT_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    r = client.audio.transcriptions.create(model=STT_MODEL, file=("lecture.wav", to_wav(audio)), prompt=JARGON_HINT)
    return r.text.strip()


def draft(transcript, images, model, seconds, client=None):
    if client is None:
        from anthropic import Anthropic
        client = Anthropic()
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.b64encode(i).decode()}} for i in images]
    content.append({"type": "text", "text": PROMPT.format(seconds=int(seconds), jargon=JARGON_HINT, transcript=transcript)})
    r = client.messages.create(model=model, max_tokens=1024, messages=[{"role": "user", "content": content}])
    return parse_reply("".join(b.text for b in r.content if b.type == "text"))


def meter(buffer):
    print("Play the stream. If the bar stays empty, audio is not reaching this program. Ctrl-C to stop.")
    while True:
        time.sleep(0.1)
        db = level(buffer.read()[-RATE // 5:])
        print(f"\r{bar(db)} {db:6.1f} dB", end="", flush=True)


def answer(buffer, model, use_screen):
    time.sleep(TAIL_SECONDS)
    audio = buffer.read()
    if level(audio) < -55:
        print("No audio heard. Run with --meter to check the routing.\n")
        return
    start = time.time()
    images = []
    if use_screen:
        try:
            images = grab_screens()
        except Exception as e:                      # the transcript alone is still useful
            print(f"(no slide: {e})")
    transcript = transcribe(audio)
    print(f"\nheard: ...{transcript[-300:]}")
    if not transcript:
        return
    reply = draft(transcript, images, model, len(audio) / RATE)
    print(f"\nQUESTION  {reply['QUESTION']}\nANSWER    {reply['ANSWER']}\nWHY       {reply['WHY']}")
    print(f"({time.time() - start:.1f} s) Check it before you send it.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-m", "--model", choices=MODELS, default="good", help="speed against quality (default: good)")
    ap.add_argument("--no-screen", action="store_true", help="audio only")
    ap.add_argument("--meter", action="store_true", help="show the input level, to check audio routing")
    ap.add_argument("--snap", action="store_true", help="save what the model would see as snap-1.jpg, snap-2.jpg, ...")
    a = ap.parse_args()

    if a.snap:
        for i, shot in enumerate(grab_screens(), 1):
            with open(f"snap-{i}.jpg", "wb") as f:
                f.write(shot)
            print(f"snap-{i}.jpg: can you read the slide?")
        return

    buffer = RingBuffer(WINDOW_SECONDS + TAIL_SECONDS)
    try:
        with listen(buffer, find_device(INPUT_DEVICE)):
            if a.meter:
                meter(buffer)
            print(f"Listening. Press Enter when a question is asked, Ctrl-C to quit. Model: {MODELS[a.model]}")
            while True:
                input()
                try:
                    answer(buffer, MODELS[a.model], not a.no_screen)
                except Exception as e:              # a network hiccup should not end the session
                    print(f"That one failed: {e}\n")
    except (KeyboardInterrupt, EOFError):
        print("\nbye")


if __name__ == "__main__":
    main()
