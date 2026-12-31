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
import os
import platform
import re
import sys
import tempfile
import threading
import warnings
from pathlib import Path

import numpy as np

from portfolio_chatbot.config import PROJECT_ROOT

HF_TOKEN_ENV = "HF_TOKEN"
LISTEN_RATE = 16_000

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
    """NeuTTS Mini 1. Its files need a Hugging Face account that accepted the terms."""

    def __init__(self, name: str) -> None:
        from neutts import NeuTTSMini

        # telemetry=False: visitors were not told about a usage report.
        self._model = NeuTTSMini(seed=0, n_threads=2, neural_engine="off", telemetry=False)
        self._name = name
        self._turn = threading.Lock()

    def speak(self, text: str) -> bytes:
        """`text` read aloud, as an MP3 file."""
        import soundfile

        with self._turn, warnings.catch_warnings():
            warnings.simplefilter("ignore")   # a sentence over 30 s is cut, which is fine here
            chunks = list(self._model.infer_stream(text, speaker=self._name, sentences=True))
        if not chunks:
            return b""
        out = io.BytesIO()
        soundfile.write(out, np.clip(np.concatenate(chunks), -1, 1),
                        self._model.sample_rate, format="MP3")
        return out.getvalue()


_TABLE_ROW = re.compile(r"^\s*\|.*$", re.MULTILINE)
_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_BARE_LINK = re.compile(r"<?(?:https?://|www\.)\S+")
_TAG = re.compile(r"<[^>]+>")
_LINE_START = re.compile(r"^\s*(?:#{1,6}\s+|>\s*|[-*+•]\s+|\d+[.)]\s+)", re.MULTILINE)
_RULE = re.compile(r"^\s*[-*_]{3,}\s*$", re.MULTILINE)
_MARKS = re.compile(r"\*+|`+|~~|(?<!\w)_+|_+(?!\w)")
_SYMBOL = re.compile("[\u2190-\u2bff\ufe0f\U0001f000-\U0001faff]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def speakable(answer: str, max_chars: int) -> str:
    """What to read aloud from a Markdown answer, in whole sentences.

    Tables, code and web addresses are left out: they are on the page, and
    heard aloud they are noise.
    """
    text = _CODE_BLOCK.sub(" ", answer)
    for pattern in (_TABLE_ROW, _RULE, _LINE_START):
        text = pattern.sub("", text)
    text = _BARE_LINK.sub("", _LINK.sub(r"\1", text))
    text = _SYMBOL.sub("", _MARKS.sub("", _TAG.sub(" ", text)))
    # A heading or a bullet has no full stop, and without one it runs on.
    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [line if line[-1] in ".!?:;," else line + "." for line in lines
             if any(c.isalnum() for c in line)]
    kept, length = [], 0
    for sentence in _SENTENCE_END.split(" ".join(lines)):
        if length + len(sentence) > max_chars:
            break
        kept.append(sentence)
        length += len(sentence) + 1
    return " ".join(kept)


__all__ = ["HF_TOKEN_ENV", "Listener", "Speaker", "library_path", "read_recording", "speakable"]
