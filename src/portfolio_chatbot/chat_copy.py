"""
chat_copy.py - the conversation as an email to the visitor.

Turns about an address, a code or a booking stay out. It goes only to an address
whose owner typed back a code, because the text holds the visitor's own words and
must not become a way to write to strangers.
"""

from __future__ import annotations

import mimetypes
import re
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path

#: Kinds of turns that are left out.
PRIVATE = frozenset({"resume", "booking", "keep"})

_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_RULE = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")
_MARKS = re.compile(r"\*\*|__|`|^#{1,6}\s+", re.MULTILINE)


def plain(markdown: str) -> str:
    """Markdown as it reads best in a plain email."""
    lines = []
    for line in re.sub(r"<br\s*/?>", " ", markdown, flags=re.IGNORECASE).splitlines():
        if _RULE.match(line) and "-" in line:
            continue
        if line.strip().startswith("|"):
            line = " | ".join(c.strip() for c in line.strip().strip("|").split("|"))
        lines.append(line.rstrip())
    text = _LINK.sub(lambda m: m[2] if m[1] == m[2] else f"{m[1]} ({m[2]})", "\n".join(lines))
    return _MARKS.sub("", text).strip()


def turns(transcript: list[dict]) -> list[dict]:
    return [m for m in transcript if m.get("kind") not in PRIVATE]


def rows(transcript: list[dict]) -> list[tuple[str, str, float]]:
    """Each question with its reply and when it was asked."""
    said = turns(transcript)
    return [(plain(q["content"]), plain(a["content"]), q.get("at", 0))
            for q, a in zip(said, said[1:]) if q["role"] == "user" and a["role"] == "assistant"]


def build_message(transcript: list[dict], subject: str, intro: list[str], outro: list[str],
                  name: str, sender: str, reply_to: str, recipient: str,
                  resume: tuple[Path, str] | None = None) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = formataddr((name, sender))
    message["Reply-To"] = reply_to
    message["To"] = recipient
    spoken = [f"{'YOU' if m['role'] == 'user' else 'AI CLONE'}:\n{plain(m['content'])}"
              for m in turns(transcript)]
    message.set_content("\n\n".join(["\n".join(intro), "----------", *spoken, "----------",
                                     "\n".join(outro)]))
    if resume:
        path, shown = resume
        kind, _ = mimetypes.guess_type(path.name)
        maintype, subtype = (kind or "application/octet-stream").split("/", 1)
        message.add_attachment(path.read_bytes(), maintype=maintype, subtype=subtype, filename=shown)
    return message


__all__ = ["PRIVATE", "build_message", "plain", "rows", "turns"]
