"""
resume_mail.py - email the resume file to an address a visitor typed.

No model is involved, and the visitor's address never reaches one. Spotting the
request is a pattern, the message is fixed text from `config.ui.resume_email`,
and the attachment is a file in the repository. A visitor chooses the recipient
and nothing else, so this cannot be used to send anybody's own words.

The page is public, so sending is capped: per visit, per address and per day.
The counts live in memory and start again when the app restarts.

The sending account comes from the environment or Streamlit secrets
(`SMTP_USER`, `SMTP_PASSWORD`), never from config.
"""

from __future__ import annotations

import mimetypes
import re
import smtplib
import ssl
import threading
from collections import Counter
from collections.abc import Callable
from datetime import date, datetime, timezone
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path

from portfolio_chatbot.config import ResumeEmailConfig

SMTP_USER_ENV = "SMTP_USER"
SMTP_PASSWORD_ENV = "SMTP_PASSWORD"
TIMEOUT_SECONDS = 20

_RESUME = r"(?:resum[eé]|résum[eé]|cv)\b"
#: Words that may stand between the verb and "resume". Keeping this list closed
#: is what separates "send me your resume" from "what experience do you have
#: listed on your resume?", which is a question for the clone.
_BETWEEN = (r"(?:(?:me|us|over|a|an|the|your|his|her|their|nikhilesh'?s?|copy|pdf|version|of|"
            r"latest|updated|current|full|master|please)\s+)*")
_REQUEST = re.compile(
    rf"\b(?:e-?mail|mail|send|share|forward|give|get|have|see|download|attach|want|need)\s+"
    rf"{_BETWEEN}{_RESUME}(?!\s+(?:says?|lists?|mentions?|shows?))"
    rf"|\b(?:send|forward)\b[^.?!]*\b{_RESUME}"
    rf"|\bcopy\s+of\s+(?:your|the|his|her|their|nikhilesh'?s?)\s+{_RESUME}"
    rf"|^\W*(?:your\s+)?{_RESUME}(?:\s+please)?\W*$",
    re.IGNORECASE,
)
#: "Send me your resuming": what the microphone, or a fast typist, makes of
#: "resume" and "CV". Only where the resume belongs, right after "send me your",
#: because elsewhere these are ordinary words.
_MISHEARD = re.compile(
    rf"\b(?:e-?mail|mail|send|share|forward|give|get|have|see|download|attach|want|need)\s+"
    rf"{_BETWEEN}(?:a|an|the|your|his|her|their|nikhilesh'?s?|latest|updated|current|full|of)\s+"
    r"(?:p?r[eé]\s?-?[sz](?:u|oo)m(?:\w{0,3}|[\s-]?(?:ay|eh|a|may))|résum\w{0,3}|rsume|resme|"
    r"c\.?\s?[vd]\.?|see\s?vee?)"
    r"(?=\W*$|[.,;?!]|\s+(?:please|to|at|by|and|over|now|via|as|in|for)\b)",
    re.IGNORECASE)
_ADDRESS = re.compile(
    r"(?<![\w.+%-])[a-z0-9](?:[a-z0-9_+%-]|\.(?=[a-z0-9_+%-])){0,63}"
    r"@(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}(?![\w@-])",
    re.IGNORECASE,
)


class BadAddress(Exception):
    """The mail server refused the recipient."""


class LimitReached(Exception):
    """A cap stopped the send. `kind` is "address", "visit" or "day"."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def is_request(text: str) -> bool:
    """Is this message asking for the resume file, not about what is in it?"""
    return bool(_REQUEST.search(text) or _MISHEARD.search(text))


def find_address(text: str) -> str | None:
    """The one email address in `text`. None when there is none, or several."""
    found = {m.group(0).lower() for m in _ADDRESS.finditer(text)}
    return found.pop() if len(found) == 1 else None


def build_message(settings: ResumeEmailConfig, attachment: Path, sender_name: str,
                  sender: str, reply_to: str, recipient: str) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = settings.subject
    message["From"] = formataddr((sender_name, sender))
    message["Reply-To"] = reply_to
    message["To"] = recipient
    message.set_content("\n".join(settings.body))

    kind, _ = mimetypes.guess_type(attachment.name)
    maintype, subtype = (kind or "application/octet-stream").split("/", 1)
    message.add_attachment(attachment.read_bytes(), maintype=maintype, subtype=subtype,
                           filename=settings.attachment_name)
    return message


def send(message: EmailMessage, host: str, port: int, user: str, password: str) -> None:
    """Hand one message to the mail server, always over an encrypted connection.

    Raises `BadAddress` for a refused recipient, and lets every other SMTP or
    network error through: the caller tells those two apart for the visitor.
    """
    tls = ssl.create_default_context()
    if port == 465:
        server = smtplib.SMTP_SSL(host, port, timeout=TIMEOUT_SECONDS, context=tls)
    else:
        server = smtplib.SMTP(host, port, timeout=TIMEOUT_SECONDS)
    with server:
        if port != 465:
            server.starttls(context=tls)
        # Google shows app passwords in four groups. The spaces are not part of it.
        server.login(user, "".join(password.split()))
        try:
            server.send_message(message)
        except smtplib.SMTPRecipientsRefused as exc:
            raise BadAddress(str(exc)) from exc


class SendLimiter:
    """Counts today's sends (UTC) for the whole app. Safe across threads."""

    def __init__(self, per_day: int, today: Callable[[], date] | None = None,
                 per_address: int = 1) -> None:
        self._per_day, self._per_address = per_day, per_address
        self._today = today or (lambda: datetime.now(timezone.utc).date())
        self._lock = threading.Lock()
        self._day: date | None = None
        self._sent: Counter[str] = Counter()

    @staticmethod
    def _mailbox(address: str) -> str:
        """`jane+a@x.com` and `jane+b@x.com` arrive in the same inbox."""
        local, _, domain = address.lower().partition("@")
        return f"{local.split('+')[0]}@{domain}"

    def reserve(self, address: str) -> None:
        """Take a slot BEFORE sending, so two tabs cannot both pass the check."""
        with self._lock:
            if self._day != self._today():
                self._day, self._sent = self._today(), Counter()
            if self._sent[self._mailbox(address)] >= self._per_address:
                raise LimitReached("address")
            if self._sent.total() >= self._per_day:
                raise LimitReached("day")
            self._sent[self._mailbox(address)] += 1

    def release(self, address: str) -> None:
        """Give the slot back after a send that failed."""
        with self._lock:
            self._sent -= Counter([self._mailbox(address)])


__all__ = ["BadAddress", "LimitReached", "SMTP_PASSWORD_ENV", "SMTP_USER_ENV", "SendLimiter",
           "build_message", "find_address", "is_request", "send"]
