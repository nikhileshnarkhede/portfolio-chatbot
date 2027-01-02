"""
voice.py - speech to text, and text to speech. No Streamlit in here.

`Listener` is TinyASR, called through its C API (`vendor/tinyasr`). `Speaker`
is NeuTTS Mini 1. Both run on this machine's CPU: a recording never leaves it,
and neither model gets near the graph, so a spoken question takes exactly the
path a typed one does.
"""

from __future__ import annotations

import ctypes as C
import gzip
import hashlib
import io
import json
import logging
import os
import platform
import re
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

import numpy as np

from portfolio_chatbot.config import PROJECT_ROOT

log = logging.getLogger(__name__)

HF_TOKEN_ENV = "HF_TOKEN"
#: A private Hugging Face repository with the owner's voice, as `you/my-voice`.
VOICE_REPO_ENV = "VOICE_REPO"
#: The two files in it, which scripts/make_voice.py writes.
VOICE_FILE, VOICE_TEXT_FILE = "my_voice.mtv", "my_voice.txt"
LISTEN_RATE = 16_000
#: What the speaking model makes.
SPEAK_RATE = 24_000

_LIBRARY = {"linux": "libtinyasr.so", "win32": "tinyasr.dll"}
_REPO = "TelegramMessenger/TinyASR"
#: One commit, and the files' hashes, because a C library parses them.
_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
_FILES = {
    "models/en-es-it-pt.tzf.gz":
        "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
    "models/silero_vad.onnx.gz":
        "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
}


# ==========================================================================
# Listening
# ==========================================================================

def library_path() -> Path | None:
    """The TinyASR build for this machine, if there is one."""
    name = _LIBRARY.get(sys.platform)
    if not name or platform.machine().lower() not in ("x86_64", "amd64"):
        return None
    path = PROJECT_ROOT / "vendor" / "tinyasr" / name
    return path if path.exists() else None


def _open_library(path: Path) -> C.CDLL:
    lib = C.CDLL(str(path))
    text, size = C.c_char_p, C.c_size_t
    signatures = {
        "tinyasr_load_file": (C.c_void_p, [text, text, text, size]),
        "tinyasr_set_threads": (None, [C.c_void_p, C.c_uint32]),
        "tinyasr_file_new": (C.c_void_p, [C.c_void_p, text, C.c_uint32, text, size]),
        "tinyasr_file_set_context": (None, [C.c_void_p, text, text, text, C.c_float]),
        "tinyasr_file_push": (None, [C.c_void_p, C.POINTER(C.c_float), size]),
        "tinyasr_file_finish": (None, [C.c_void_p]),
        "tinyasr_file_next": (text, [C.c_void_p]),
        "tinyasr_file_free": (None, [C.c_void_p]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    return lib


def _model_file(name: str, folder: Path) -> Path:
    """Download one model file, check it, and unpack it into `folder`."""
    from huggingface_hub import hf_hub_download

    packed = Path(hf_hub_download(_REPO, name, revision=_REVISION)).read_bytes()
    if hashlib.sha256(packed).hexdigest() != _FILES[name]:
        raise ValueError(f"{name} is not the file this app was built for")
    target = folder / Path(name).stem
    target.write_bytes(gzip.decompress(packed))
    return target


class Listener:
    """TinyASR. Loading downloads about 34 MB the first time."""

    def __init__(self) -> None:
        path = library_path()
        if path is None:
            raise RuntimeError("no TinyASR build for this machine")
        self._lib = _open_library(path)
        error = C.create_string_buffer(512)
        with tempfile.TemporaryDirectory() as folder:   # unpacked files are read once
            asr, vad = (_model_file(name, Path(folder)) for name in _FILES)
            self._models = self._lib.tinyasr_load_file(
                os.fsencode(asr), os.fsencode(vad), error, len(error))
        if not self._models:
            raise RuntimeError(f"TinyASR did not load: {error.value.decode()}")
        self._lib.tinyasr_set_threads(self._models, 2)

    def transcribe(self, samples: np.ndarray, vocabulary: str = "") -> str:
        """The words in 16 kHz mono audio. `vocabulary` is text with names to expect."""
        pcm = np.ascontiguousarray(samples, dtype=np.float32)
        error = C.create_string_buffer(512)
        job = self._lib.tinyasr_file_new(self._models, b"en", 0, error, len(error))
        if not job:
            raise RuntimeError(f"TinyASR: {error.value.decode()}")
        try:
            if vocabulary:
                self._lib.tinyasr_file_set_context(job, vocabulary.encode(), None, None, 0.0)
            self._lib.tinyasr_file_push(job, pcm.ctypes.data_as(C.POINTER(C.c_float)), len(pcm))
            self._lib.tinyasr_file_finish(job)
            words: list[str] = []
            while (piece := self._lib.tinyasr_file_next(job)) is not None:
                words += [word["text"] for word in json.loads(piece)]
        finally:
            self._lib.tinyasr_file_free(job)
        # It writes "..." where the voice did not sound finished. Nobody typed that.
        return " ".join(" ".join(words).split()).removesuffix("...")


def read_recording(data: bytes, max_seconds: int) -> np.ndarray:
    """A recording as 16 kHz mono samples, cut at `max_seconds`."""
    import soundfile

    with soundfile.SoundFile(io.BytesIO(data)) as file:
        rate = file.samplerate
        samples = file.read(rate * max_seconds, dtype="float32", always_2d=True).mean(axis=1)
    if rate != LISTEN_RATE and len(samples):
        # The page records at 16 kHz already. This is for a browser that does not.
        wanted = np.arange(int(len(samples) * LISTEN_RATE / rate)) * rate / LISTEN_RATE
        samples = np.interp(wanted, np.arange(len(samples)), samples)
    return samples.astype(np.float32)


# ==========================================================================
# Speaking
# ==========================================================================

class Speaker:
    """NeuTTS Mini 1. Its files need a Hugging Face account that accepted the terms.

    `name` is a stock voice. With `own_voice`, a repository that `HF_TOKEN` can
    read, it speaks in the voice kept there; `is_own` says whether that worked.
    """

    def __init__(self, name: str, own_voice: str = "") -> None:
        from neutts import NeuTTSMini

        # telemetry=False: visitors were not told about a usage report.
        self._model = NeuTTSMini(seed=0, n_threads=2, neural_engine="off", telemetry=False)
        self._name = name
        self._turn = threading.Lock()
        self.is_own = False
        if own_voice:
            try:
                self._add(own_voice)
            except Exception:
                # A stock voice is better than none. The log says why it is not theirs.
                log.exception("Could not load the voice in %s", own_voice)

    def _add(self, repo: str) -> None:
        from huggingface_hub import hf_hub_download

        file, text = (hf_hub_download(repo, name) for name in (VOICE_FILE, VOICE_TEXT_FILE))
        self._model.add_voice("own", file, Path(text).read_text(encoding="utf-8-sig").strip())
        self._name, self.is_own = "own", True

    def speak(self, pieces: list[str], made: list[np.ndarray],
              tick: Callable[[], object] = lambda: None) -> Iterator[bytes]:
        """`parts` of a text read aloud, as MP3 files that each start at the beginning.

        The first is short, so it is ready soon. Each next one holds more, and
        the last holds everything: a long answer is made while it is heard.

        `made` collects the sound of each part. Given again after a stop, it saves
        making those twice. `tick` is called several times a second and may raise
        to stop: a visitor who interrupts should not wait for the part to end.
        """
        for n, part in enumerate(pieces):
            if n == len(made):
                # One part per turn, so a long answer does not hold up other visitors.
                with self._turn, closing(self._model.infer_stream(
                        part, speaker=self._name, sentences=True)) as chunks:
                    sound = [np.zeros(0, dtype=np.float32)]
                    for chunk in chunks:
                        sound.append(chunk)
                        tick()
                made.append(np.concatenate(sound))
            if sum(map(len, made[:n + 1])):
                yield self._mp3(np.concatenate(made[:n + 1]))

    def _mp3(self, samples: np.ndarray) -> bytes:
        import soundfile

        out = io.BytesIO()
        soundfile.write(out, np.clip(samples, -1, 1), self._model.sample_rate, format="MP3")
        return out.getvalue()


#: How often `levels` measures. The same in ui/live_screen.js.
_LEVELS_PER_SECOND = 20


def levels(sound: np.ndarray, rate: int = SPEAK_RATE) -> str:
    """How loud a voice is from moment to moment, a digit from 0 to 9 for each."""
    step = rate // _LEVELS_PER_SECOND
    if not len(sound):
        return ""
    padded = np.pad(sound, (0, -len(sound) % step)).reshape(-1, step)
    loudness = np.sqrt((padded ** 2).mean(axis=1))
    top = max(float(np.percentile(loudness, 95)), 1e-4)
    return "".join(str(int(x)) for x in np.clip(loudness / top * 9, 0, 9))


#: The model stops a sentence after 30 seconds, which is about 550 characters.
_LONGEST_SENTENCE = 300
_FIRST_PART, _LONGEST_PART = 200, 1600
#: In a conversation, a quick first sentence matters more.
FIRST_PART_LIVE = 80


def _sentences(text: str) -> Iterator[str]:
    """Whole sentences. One that is too long to say in one go is split at a comma or a space."""
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > _LONGEST_SENTENCE:
            at = max(sentence.rfind(mark, 0, _LONGEST_SENTENCE) for mark in (", ", "; ", ": "))
            if at < _LONGEST_SENTENCE // 3:
                at = sentence.rfind(" ", 1, _LONGEST_SENTENCE)
            at = at + 1 if at > 0 else _LONGEST_SENTENCE
            yield sentence[:at].strip()
            sentence = sentence[at:].strip()
        if sentence:
            yield sentence


def parts(text: str, first: int = _FIRST_PART) -> Iterator[str]:
    """The text in pieces that double in size: each is made while the ones before it play."""
    size, part = first, ""
    for sentence in _sentences(text):
        if part and len(part) + 1 + len(sentence) > size:
            yield part
            size, part = min(size * 2, _LONGEST_PART), ""
        part = f"{part} {sentence}".strip()
    if part:
        yield part


_TABLE_HEAD = re.compile(r"^\s*\|.*\n\s*\|[\s:|-]+$", re.MULTILINE)
_TABLE_ROW = re.compile(r"^\s*\|(.*?)\|?\s*$", re.MULTILINE)
_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_BARE_LINK = re.compile(r"<?(?:https?://|www\.)\S+")
_TAG = re.compile(r"<[^>]+>")
_LINE_START = re.compile(r"^\s*(?:#{1,6}\s+|>\s*|[-*+•]\s+|\d+[.)]\s+)", re.MULTILINE)
_RULE = re.compile(r"^\s*[-*_]{3,}\s*$", re.MULTILINE)
_MARKS = re.compile(r"\*+|`+|~~|(?<!\w)_+|_+(?!\w)")
_SYMBOL = re.compile("[\u2190-\u2bff\ufe0f\U0001f000-\U0001faff]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def speakable(answer: str) -> str:
    """The whole of a Markdown answer, as it would be said.

    Only code and web addresses are left out. A table is read row by row,
    without its headings.
    """
    text = _TABLE_HEAD.sub("", _CODE_BLOCK.sub(" ", answer))
    text = _TABLE_ROW.sub(lambda row: ", ".join(
        cell.strip() for cell in row[1].split("|") if cell.strip()), text)
    for pattern in (_RULE, _LINE_START):
        text = pattern.sub("", text)
    text = _BARE_LINK.sub("", _LINK.sub(r"\1", text))
    text = _SYMBOL.sub("", _MARKS.sub("", _TAG.sub(" ", text)))
    # A heading or a bullet has no full stop, and without one it runs on.
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return " ".join(line if line[-1] in ".!?:;," else line + "." for line in lines
                    if any(c.isalnum() for c in line))


# ==========================================================================
# A live conversation
# ==========================================================================

_FILLER = (r"(?:u+h+|u+m+|m+|h+m+|mm+|hmm+|ah+|oh|hm|uh[\s-]*huh|mm+[\s-]*hmm*|yeah|yep|yes|ok|okay|right|"
           r"sure|cool|nice|great|good|wow|i see|got it|makes sense|interesting|perfect|exactly)")
_ONLY_FILLER = re.compile(rf"\W*{_FILLER}(?:\W+{_FILLER})*\W*", re.IGNORECASE)
_STOP_WORD = (r"(?:stop|wait|hold on|hang on|pause|enough|that.?s enough|one second|one moment|a second|"
              r"just|please|ok|okay|sorry|thanks|thank you|no|talking)")
_ONLY_STOP = re.compile(rf"\W*{_STOP_WORD}(?:\W+{_STOP_WORD})*\W*", re.IGNORECASE)


def is_filler(text: str) -> bool:
    """"Mm-hmm", "okay, got it": what a listener says without wanting the turn."""
    return bool(_ONLY_FILLER.fullmatch(text))


def is_stop(text: str) -> bool:
    """"Wait, hold on": be quiet, with nothing to answer."""
    return bool(_ONLY_STOP.fullmatch(text))


def is_echo(text: str, answer: str) -> bool:
    """Whether the microphone heard the clone itself. Needs two words to tell.

    It is usually only two or three, because hearing them stops the clone.
    """
    heard, said = (re.findall(r"[a-z0-9]+", t.lower()) for t in (text, answer))
    if len(heard) < 2:
        return False
    known = set(zip(said, said[1:]))
    pairs = list(zip(heard, heard[1:]))
    return sum(pair in known for pair in pairs) >= 0.7 * len(pairs)


__all__ = ["FIRST_PART_LIVE", "HF_TOKEN_ENV", "VOICE_FILE", "VOICE_REPO_ENV", "VOICE_TEXT_FILE",
           "Listener", "Speaker", "is_echo", "is_filler", "is_stop", "library_path", "parts",
           "read_recording", "speakable"]
