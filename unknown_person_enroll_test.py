#!/usr/bin/env python3
"""Pure tests for unknown_person_enroll helpers -- no camera, model, or audio."""
import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import unknown_person_enroll as upe  # noqa: E402
from unknown_person_enroll import (  # noqa: E402
    LogTail, TTS_DONE_RE, TTS_META_RE, TTS_START_RE,
    canonical_name, parse_voice_line, select_views,
)


def check(label, condition):
    print(("PASS " if condition else "FAIL ") + label)
    if not condition:
        raise SystemExit(1)


check("canonical bare name", canonical_name("Ray.") == "ray")
check("canonical phrase", canonical_name("My name is Ray!") == "ray")
check("canonical punctuation", canonical_name("Jose-Luis?") == "jose-luis")

check("confirm line", parse_voice_line("[name] confirm: Ray") == ("confirm", "ray"))
check("adopted line", parse_voice_line("[name] adopted: Eugene") == ("adopted", "eugene"))
check("question line", parse_voice_line("[tts] Hello! What is your name?") ==
      ("question", None))
check("unrelated line", parse_voice_line("[tts] I can't move right now.") == (None, None))

check("TTS start regex", TTS_START_RE.search("[tts] Hello! What is your name?").group(1) ==
      "Hello! What is your name?")
check("TTS metadata regex", bool(TTS_META_RE.search("[tts] Kokoro CUDA voice=af_heart")) and
      not TTS_META_RE.search("[tts] Hello! What is your name?"))
check("TTS done regex", bool(TTS_DONE_RE.search("[tts]  local playback done (3275 ms clip)")) and
      bool(TTS_DONE_RE.search("[tts] local playback failed")) and
      not TTS_DONE_RE.search("[tts] Hello! What is your name?"))

views = [
    [1.0, 0.0, 0.0],
    [0.9, 0.1, 0.0],
    [0.0, 1.0, 0.0],
]
kept = select_views(views, 2)
check("select_views keeps count", len(kept) == 2)
check("select_views drops outlier", all(v[0] > v[1] for v in kept))

with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "voice.log")
    with open(path, "w") as fh:
        fh.write("[name] adopted: OLD\n")
    tail = LogTail(path)
    tail.seek_end()
    with open(path, "a") as fh:
        fh.write("[name] confirm: Ray\n[name] adopted: Ray\n")
    lines = tail.lines()
    check("log tail reads only new lines", len(lines) == 2)
    check("log tail parses adoption", parse_voice_line(lines[-1]) == ("adopted", "ray"))

    # Full mocked voice exchange: hello -> question -> confirm -> yes -> adopted.
    voice_log = os.path.join(td, "voice2.log")
    open(voice_log, "w").close()
    sent = []
    llava_calls = []
    original_send = upe.send_udp
    original_status = upe.llava_status
    original_set_llava = upe.set_llava
    upe.llava_status = lambda: True
    upe.set_llava = lambda enabled: llava_calls.append(enabled) or True

    def fake_send(text, host, port):
        sent.append(text)
        with open(voice_log, "a") as fh:
            if text == "hello":
                fh.write("[tts] Hello! What is your name?\n")
                fh.write("[name] confirm: Ray\n")
            elif text == "yes":
                fh.write("[name] adopted: Ray\n")

    upe.send_udp = fake_send
    try:
        args = argparse.Namespace(
            dry_run=False, udp_host="127.0.0.1", udp_port=5599,
            voice_timeout=3.0, require_confirmation=False)
        adopted = upe.ask_for_name(args, LogTail(voice_log))
    finally:
        upe.send_udp = original_send
        upe.llava_status = original_status
        upe.set_llava = original_set_llava
    check("mocked voice flow adopts name", adopted == "ray")
    check("mocked voice auto-confirms", sent == ["hello", "yes"])
    check("ask_for_name leaves narration to the ducker", llava_calls == [])

    # The ducker pauses on every spoken reply and resumes only on the done line.
    original_status = upe.llava_status
    original_set_llava = upe.set_llava
    status = [True]
    ducker_calls = []
    upe.llava_status = lambda: status[0]
    upe.set_llava = lambda enabled: ducker_calls.append(enabled) or True
    try:
        ducker = upe.NarrationDucker(voice_log)
        ducker.handle("[tts] Hello! What is your name?")
        check("ducker pauses on speech start", ducker_calls == [False])
        check("ducker tracks paused state", ducker.paused_by_us and
              ducker.speaking_until > 0)

        ducker.handle("[tts] Kokoro CUDA voice=af_heart pcm_bytes=93600")
        ducker.handle("[tts]  (PCM -> local aplay pipewire, 2.925 s)")
        check("ducker ignores TTS metadata", ducker_calls == [False])

        ducker.handle("[tts]  local playback done (3275 ms clip)")
        check("ducker resumes on playback done", ducker_calls == [False, True])
        check("ducker clears speech state", not ducker.paused_by_us and
              ducker.speaking_until == 0)

        status[0] = False
        ducker.handle("[tts] How are you doing, Ray?")
        check("ducker leaves manual pause alone", ducker_calls == [False, True])
        ducker.handle("[tts] local playback failed")
        check("ducker clears state after failed playback",
              not ducker.paused_by_us and ducker.speaking_until == 0)
    finally:
        upe.llava_status = original_status
        upe.set_llava = original_set_llava

    # A cold `rig.sh start all` runs this watcher before the live view exists.
    # start() must stay alive and duck as soon as the live view comes up.
    original_status = upe.llava_status
    original_set_llava = upe.set_llava
    status = [None]
    cold_calls = []
    upe.llava_status = lambda: status[0]
    upe.set_llava = lambda enabled: cold_calls.append(enabled) or True
    try:
        ducker = upe.NarrationDucker(voice_log)
        ducker.start()
        check("ducker starts before live view answers",
              ducker.thread is not None and ducker.thread.is_alive())
        status[0] = True
        ducker.handle("[tts] Hello! What is your name?")
        check("ducker ducks once live view is up", cold_calls == [False])
        ducker.handle("[tts] local playback done (100 ms clip)")
        check("ducker resumes after cold start", cold_calls == [False, True])
        ducker.stop()
    finally:
        upe.llava_status = original_status
        upe.set_llava = original_set_llava

print("all unknown_person_enroll helper tests passed")
