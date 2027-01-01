"""
Make the clone's voice from a recording of you.

    python scripts/make_voice.py recording.wav "Every word you say in it."

Needs HF_TOKEN, from the environment, .env or .streamlit/secrets.toml. The
recording stays on this computer. The results go to secrets/voice/, which git
ignores; docs/MAKE_YOUR_OWN.md says where to put them. Only use your own voice,
or that of somebody who agreed.
"""

from __future__ import annotations

import argparse
import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from portfolio_chatbot.voice import (  # noqa: E402
    HF_TOKEN_ENV,
    VOICE_FILE,
    VOICE_TEXT_FILE,
    Listener,
    read_recording,
)

FOLDER = ROOT / "secrets" / "voice"
SAMPLE = ("Thanks for stopping by. I work on predictive maintenance, language models and "
          "calibration. Which of these would you like to hear about?")


def _load_token() -> bool:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    secrets = ROOT / ".streamlit" / "secrets.toml"
    if not os.environ.get(HF_TOKEN_ENV) and secrets.exists():
        token = tomllib.loads(secrets.read_text(encoding="utf-8-sig")).get(HF_TOKEN_ENV)
        if token:
            os.environ[HF_TOKEN_ENV] = str(token)
    return bool(os.environ.get(HF_TOKEN_ENV))


def _print_heard(recording: Path) -> None:
    """What the app's own listener hears: a word that is off ruins the voice."""
    try:
        heard = Listener().transcribe(read_recording(recording.read_bytes(), max_seconds=20))
        print(f"The recording seems to say: {heard}\nIf your text differs, fix it and run this again.")
    except Exception as error:   # only a help: the voice can be made without it
        print(f"Could not check the words ({error}).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make the clone's voice from a recording of you.")
    parser.add_argument("recording", type=Path, help="5 to 8 seconds of speech, as WAV, FLAC or MP3")
    parser.add_argument("transcript", help="every word said in the recording, in quotes")
    args = parser.parse_args(argv)

    if not args.recording.is_file():
        print(f"There is no file {args.recording}")
        return 1
    if not _load_token():
        print(f"{HF_TOKEN_ENV} is missing. Put it in .streamlit/secrets.toml.")
        return 1

    _print_heard(args.recording)
    import soundfile
    from neutts import NeuTTSMini

    FOLDER.mkdir(parents=True, exist_ok=True)
    text = args.transcript.strip()
    model = NeuTTSMini(seed=0, neural_engine="off", telemetry=False)
    # It warns about noise, echo, or words that do not match the recording.
    model.add_voice("own", args.recording, text, save_as=FOLDER / VOICE_FILE)
    (FOLDER / VOICE_TEXT_FILE).write_text(text, encoding="utf-8")
    soundfile.write(FOLDER / "sample.wav", model.infer(SAMPLE, speaker="own"), model.sample_rate)
    print(f"\nDone. Listen to {FOLDER / 'sample.wav'}\n"
          f"Then upload {VOICE_FILE} and {VOICE_TEXT_FILE} from that folder to your PRIVATE "
          "Hugging Face repository.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
