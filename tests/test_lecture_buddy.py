"""Everything that does not need a sound card, a screen or a paid API call."""
import io
import wave
from types import SimpleNamespace as NS

import numpy as np

import lecture_buddy as lb


def test_ring_buffer_keeps_only_the_latest_audio_in_order():
    b = lb.RingBuffer(1, rate=10)
    b.write(np.arange(4))
    assert b.read().tolist() == [0, 1, 2, 3]
    b.write(np.arange(4, 13))
    assert b.read().tolist() == list(range(3, 13))
    b.write(np.arange(100, 125))                    # longer than the buffer
    assert b.read().tolist() == list(range(115, 125))


def test_level_and_bar():
    assert lb.level(np.zeros(100)) == -120
    assert abs(lb.level(np.ones(100))) < 1e-6
    assert lb.bar(-120, 10) == "." * 10 and lb.bar(0, 10) == "#" * 10


def test_wav_round_trip():
    tone = np.sin(np.linspace(0, 50, 1600)).astype(np.float32)
    with wave.open(io.BytesIO(lb.to_wav(tone))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (16000, 1, 1600)
        back = np.frombuffer(w.readframes(1600), "<i2") / 32767
    assert np.abs(back - tone).max() < 1e-3


def test_parse_reply():
    r = lb.parse_reply("QUESTION: Why?\n**ANSWER:** Because the clock\nedge comes first.\nWHY: Setup: it must settle.")
    assert r == {"QUESTION": "Why?", "ANSWER": "Because the clock edge comes first.", "WHY": "Setup: it must settle."}
    assert lb.parse_reply("Just text")["ANSWER"] == "Just text"


def test_requests_carry_the_jargon_the_transcript_and_the_slide():
    sent = {}

    def stt(**k):
        sent["stt"] = k
        return NS(text=" what is setup time? ")

    def llm(**k):
        sent["llm"] = k
        return NS(content=[NS(type="text", text="QUESTION: q\nANSWER: a\nWHY: w")])

    text = lb.transcribe(np.zeros(1600), NS(audio=NS(transcriptions=NS(create=stt))))
    assert text == "what is setup time?" and sent["stt"]["prompt"] == lb.JARGON_HINT
    out = lb.draft(text, [b"jpeg"], "some-model", 45, NS(messages=NS(create=llm)))
    assert out["ANSWER"] == "a" and sent["llm"]["model"] == "some-model"
    image, words = sent["llm"]["messages"][0]["content"]
    assert image["source"]["data"] == "anBlZw==" and text in words["text"] and lb.JARGON_HINT in words["text"]
