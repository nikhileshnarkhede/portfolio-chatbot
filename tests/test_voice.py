"""Asking by microphone and hearing the answer. No model is downloaded here."""

from __future__ import annotations

import io

import numpy as np
import pytest

from portfolio_chatbot import voice
from portfolio_chatbot.config import PROJECT_ROOT

soundfile = pytest.importorskip("soundfile")
pytest.importorskip("streamlit")

from langchain_core.messages import AIMessage  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from ui.components import voice as voice_ui  # noqa: E402

REAL_SPEAKER = voice.Speaker
APP = str(PROJECT_ROOT / "ui" / "app.py")


def _wav(seconds: float, rate: int, channels: int = 1) -> bytes:
    out = io.BytesIO()
    soundfile.write(out, np.zeros((int(seconds * rate), channels)), rate, format="WAV")
    return out.getvalue()


@pytest.mark.parametrize("rate, channels", [(16_000, 1), (48_000, 2)])
def test_a_recording_becomes_16_khz_mono_and_is_cut(rate, channels):
    samples = voice.read_recording(_wav(3, rate, channels), max_seconds=2)
    assert samples.shape == (32_000,) and samples.dtype == np.float32


def test_code_and_addresses_are_not_read_aloud():
    answer = ("## Projects\n\nI built **two** [chatbots](https://github.com/x) 🚀\n\n"
              "- Uses snake_case\n- See https://example.com/a\n\n```python\nprint(1)\n```\nDone!")
    assert voice.speakable(answer) == (
        "Projects. I built two chatbots. Uses snake_case. See. Done!")


def test_a_table_is_read_row_by_row():
    answer = "Two:\n\n| Name | Tool |\n|---|:--|\n| **A** | B |\n| C | D |\n\nThat's it."
    assert voice.speakable(answer) == "Two: A, B. C, D. That's it."


def test_a_long_answer_is_read_to_the_end_and_starts_with_a_short_part():
    text = " ".join(f"Sentence number {n} is about one more thing I did." for n in range(120))
    pieces = list(voice.parts(text))
    assert " ".join(pieces) == text
    assert len(pieces[0]) <= 200 and max(map(len, pieces)) <= 1600


def test_a_sentence_too_long_for_the_model_is_split_without_losing_words():
    for text in (", ".join(f"tool {n}" for n in range(200)), "word " * 300 + "end", "x" * 1000):
        pieces = list(voice._sentences(text))
        assert max(map(len, pieces)) <= 300
        assert "".join(pieces).replace(" ", "") == text.replace(" ", "")


class FakeSpeaker:
    said: list[str] = []

    def __init__(self, name, own_voice=""):
        self.is_own = bool(own_voice)

    def speak(self, pieces, made, tick):
        self.said.append(" ".join(pieces))
        yield _wav(0.1, 24_000)
        yield _wav(0.2, 24_000)


@pytest.fixture
def app(cfg, fake_index, monkeypatch):
    class FakeLLM:
        def stream(self, _p):
            yield AIMessage(content="I built **projects**.")

        def invoke(self, _p):
            return AIMessage(content="earlier turns")

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.delenv("VOICE_REPO", raising=False)
    monkeypatch.setattr("portfolio_chatbot.nodes.generate.build_llm",
                        lambda c, model=None: FakeLLM())
    from portfolio_chatbot import graph
    graph.clear_cache()
    voice_ui._speaker.clear()
    FakeSpeaker.said = []
    monkeypatch.setattr(voice, "Speaker", FakeSpeaker)
    return AppTest.from_file(APP, default_timeout=120)


def _listen_buttons(at):
    return [b for b in at.button if b.label == "Listen"]


def test_a_typed_question_is_read_aloud_only_on_request(app):
    app.run()
    app.chat_input[0].set_value("Tell me about your projects").run()
    assert not app.exception and FakeSpeaker.said == []
    _listen_buttons(app)[0].click().run()
    assert not app.exception and FakeSpeaker.said == ["I built projects."]
    assert app.session_state.transcript[-1]["audio"] == [_wav(0.1, 24_000), _wav(0.2, 24_000)] and not _listen_buttons(app)


def test_a_spoken_question_is_answered_aloud(app):
    app.run()
    app.session_state.voice_reply = True
    app.chat_input[0].set_value("Tell me about your projects").run()
    assert not app.exception and FakeSpeaker.said == ["I built projects."]


def test_the_owners_voice_is_labelled_as_ai(app, cfg, monkeypatch):
    def captions():
        return [c.value for c in app.caption]

    label = cfg.ui.voice.own_voice_label
    app.run()
    app.chat_input[0].set_value("Tell me about your projects").run()
    _listen_buttons(app)[0].click().run()
    assert label not in captions()

    monkeypatch.setenv("VOICE_REPO", "me/my-voice")
    app.chat_input[0].set_value("Tell me about your projects").run()
    _listen_buttons(app)[0].click().run()
    assert not app.exception and captions().count(label) == 1
    app.run()
    assert captions().count(label) == 1


class FakeModel:
    sample_rate = 24_000

    def __init__(self, **_):
        self.voices = {}

    def add_voice(self, name, audio, transcript, save_as=None):
        self.voices[name] = (str(audio), transcript)
        if save_as:
            save_as.write_bytes(b"MTV1")

    def infer(self, text, speaker):
        return np.zeros(2400)

    def infer_stream(self, text, speaker, sentences):
        self.used = speaker
        yield np.zeros(2400)


def test_the_owners_voice_comes_from_the_private_repository(monkeypatch, tmp_path):
    (tmp_path / "my_voice.txt").write_text("What I say.\n", encoding="utf-8-sig")
    monkeypatch.setattr("neutts.NeuTTSMini", FakeModel)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, name: str(tmp_path / name))
    speaker = voice.Speaker("arthur", "me/my-voice")
    assert list(speaker.speak(["Hello."], [])) and speaker.is_own and speaker._model.used == "own"
    assert speaker._model.voices["own"] == (str(tmp_path / "my_voice.mtv"), "What I say.")


def test_without_the_owners_voice_the_stock_voice_speaks(monkeypatch):
    def missing(*_):
        raise FileNotFoundError("no such repository")

    monkeypatch.setattr("neutts.NeuTTSMini", FakeModel)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", missing)
    speaker = voice.Speaker("arthur", "me/my-voice")
    assert list(speaker.speak(["Hello."], [])) and not speaker.is_own and speaker._model.used == "arthur"


def test_an_interruption_stops_the_speech_at_once_and_it_can_go_on_later(monkeypatch):
    monkeypatch.setattr("neutts.NeuTTSMini", FakeModel)
    speaker, made = voice.Speaker("arthur"), []
    clips = speaker.speak(["One.", "Two."], made, lambda: None)
    next(clips)

    def interrupt():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        list(speaker.speak(["One.", "Two."], made, interrupt))
    assert len(made) == 1 and not speaker._turn.locked()
    assert len(list(speaker.speak(["One.", "Two."], made))) == 2 and len(made) == 2


def test_what_a_listener_says_is_told_from_a_question():
    assert all(map(voice.is_filler, ["Mm-hmm.", "Okay, got it.", "Yeah", "Uh huh."]))
    assert all(map(voice.is_stop, ["Wait, hold on.", "Stop.", "Okay, thank you."]))
    for question in ("Why?", "Okay, what about Python?", "Stop, what did you build?", "Right to work?"):
        assert not voice.is_filler(question) and not voice.is_stop(question)
    answer = "I built a retrieval chatbot with LangGraph, and it runs on Streamlit."
    assert voice.is_echo("built a retrieval chatbot with LangGraph", answer)
    assert voice.is_echo("It runs.", answer) and not voice.is_echo("Why?", answer)
    assert not voice.is_echo("Why did you build a retrieval chatbot?", answer)


@pytest.fixture
def live(app, monkeypatch):
    """The app with the switch on. `live(text, over)` is the visitor speaking."""
    monkeypatch.setattr(voice_ui, "can_listen", lambda _: True)
    monkeypatch.setattr(voice_ui, "_switch", lambda *_: True)
    monkeypatch.setattr(voice_ui, "_understand", lambda _, audio: audio)
    app.run()

    def speak(text, over=False):
        app.session_state.live_said = {"audio": text, "over": over}
        app.run()
        assert not app.exception
        return [m["content"] for m in app.session_state.transcript if m["role"] == "user"]

    speak.app = app
    return speak


def test_live_speech_is_answered_aloud(live):
    assert live("What did you build?") == ["What did you build?"]
    assert FakeSpeaker.said == ["I built projects."]


def test_live_noise_and_fillers_do_not_become_questions(live):
    live("What did you build?")
    assert live("", over=True) == live("Mm-hmm.", over=True) == ["What did you build?"]
    assert live.app.session_state.live_ignored == 2 and len(FakeSpeaker.said) == 1


def test_a_question_cut_by_a_pause_is_put_together(live):
    live.app.session_state.transcript = [{"role": "user", "content": "Tell me about"}]
    assert live("your projects.") == ["Tell me about your projects."]


def test_noise_while_the_answer_is_made_does_not_lose_it(live):
    live.app.session_state.transcript = [{"role": "user", "content": "What did you build?"}]
    assert live("") == ["What did you build?"]
    assert live.app.session_state.transcript[-1]["content"] == "I built **projects**."


def test_an_answer_goes_on_after_noise_and_ends_after_stop(live):
    def answer():
        return [{"role": "user", "content": "Hi there"},
                {"role": "assistant", "content": "I built it.", "pieces": ["I built it."], "made": []}]

    live.app.session_state.transcript = answer()
    live("Okay.", over=True)
    assert FakeSpeaker.said == ["I built it."]
    live.app.session_state.transcript = answer()
    live("Wait, stop.", over=True)
    live("", over=False)
    assert FakeSpeaker.said == ["I built it."]


def test_leaving_the_interview_leaves_the_rest_unsaid(live, monkeypatch):
    live.app.session_state.transcript = [
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "I built it.", "pieces": ["I built it."], "made": []}]
    monkeypatch.setattr(voice_ui, "_switch", lambda *_: False)
    live.app.run()
    assert not live.app.exception and FakeSpeaker.said == []
    assert _listen_buttons(live.app)

    monkeypatch.setattr(voice_ui, "_switch", lambda *_: True)
    live.app.run()
    assert FakeSpeaker.said == []


def test_the_live_screen_gets_the_words_and_how_loud_they_are(live, monkeypatch):
    monkeypatch.setattr("neutts.NeuTTSMini", FakeModel)
    monkeypatch.setattr(voice, "Speaker", REAL_SPEAKER)
    live("What did you build?")
    assert live.app.session_state.transcript[-1]["spoken"] == [("I built projects.", "00")]


def test_loudness_is_twenty_digits_a_second():
    quiet, loud = np.zeros(24_000), np.full(24_000, 0.3)
    assert voice.levels(np.concatenate([quiet, loud])) == "0" * 20 + "9" * 20
    assert voice.levels(np.zeros(0)) == "" and len(voice.levels(np.zeros(1_300))) == 2


class FakeListener:
    def transcribe(self, samples):
        return "What I say."


def test_make_voice_writes_what_the_app_reads(monkeypatch, tmp_path, capsys):
    from scripts import make_voice

    recording = tmp_path / "me.wav"
    recording.write_bytes(_wav(6, 48_000))
    monkeypatch.setattr("neutts.NeuTTSMini", FakeModel)
    monkeypatch.setattr(make_voice, "Listener", FakeListener)
    monkeypatch.setattr(make_voice, "FOLDER", tmp_path / "voice")
    monkeypatch.setenv("HF_TOKEN", "test-token")
    assert make_voice.main([str(recording), "What I say."]) == 0
    assert (tmp_path / "voice" / voice.VOICE_FILE).exists()
    assert (tmp_path / "voice" / voice.VOICE_TEXT_FILE).read_text(encoding="utf-8") == "What I say."
    assert (tmp_path / "voice" / "sample.wav").exists()
    assert "seems to say: What I say." in capsys.readouterr().out


def test_a_voice_that_fails_leaves_the_written_answer(app, monkeypatch):
    def refuse(*_):
        raise PermissionError("accept the terms")

    monkeypatch.setattr(voice, "Speaker", refuse)
    app.run()
    app.chat_input[0].set_value("Tell me about your projects").run()
    _listen_buttons(app)[0].click().run()
    assert not app.exception
    assert app.session_state.transcript[-1]["content"] == "I built **projects**."
    assert voice_ui.NOT_SPOKEN in [c.value for c in app.caption]
    app.run()
    assert not _listen_buttons(app)


def test_without_a_token_there_is_no_listen_button(app, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    app.run()
    app.chat_input[0].set_value("Tell me about your projects").run()
    assert not app.exception and not _listen_buttons(app)


@pytest.mark.skipif(voice.library_path() is None, reason="no TinyASR build for this machine")
def test_the_shipped_library_has_every_function_the_listener_calls():
    assert voice._open_library(voice.library_path())


def test_the_pause_script_gets_its_settings_and_knows_streamlits_buttons(app, cfg, monkeypatch):
    """The script presses buttons by label. An update that renames them fails here."""
    from pathlib import Path

    import streamlit

    scripts = []
    monkeypatch.setattr("streamlit.html", lambda body, **_: scripts.append(body))
    monkeypatch.setattr(voice, "library_path", lambda: Path("tinyasr"))
    app.run()
    assert not app.exception
    assert f"PAUSE_MS = {round(cfg.ui.voice.pause_seconds * 1000)};" in scripts[0]
    assert "__" not in scripts[0]

    labels = {"Start recording", "Submit recording", "Cancel recording"}
    assert all(f'"{label}"' in scripts[0] for label in labels)
    for bundle in (Path(streamlit.__file__).parent / "static").rglob("*.js"):
        text = bundle.read_text(encoding="utf-8", errors="ignore")
        labels -= {label for label in labels if label in text}
    assert not labels
