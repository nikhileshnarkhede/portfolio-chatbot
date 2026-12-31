"""
Tests for emailing the resume. No mail leaves the machine: the SMTP classes are
replaced, and the app tests stop at `resume_mail.send`.
"""

from __future__ import annotations

import smtplib
from datetime import date

import pytest

from portfolio_chatbot import resume_mail
from portfolio_chatbot.resume_mail import LimitReached, SendLimiter, find_address, is_request


@pytest.mark.parametrize("text", [
    "Can you email me your resume?", "send your resume to jane@acme.com", "Resume please",
    "could I get a copy of your CV", "I'd like to see your résumé", "share the latest resume",
    "Please send over Nikhilesh's resume", "Where can I download your resume?", "CV",
    "Can you send it, the resume I mean?", "I would like a copy of your resume",
    # Misheard by the microphone.
    "Can you send me a resuming?", "Send me your resumed.", "share your rezoom",
    "Could you email me your CD, please?", "I want a copy of your C.V.",
])
def test_requests_for_the_file_are_recognised(text):
    assert is_request(text)


@pytest.mark.parametrize("text", [
    "What experience do you have on your resume?", "Which email is on your resume?",
    "What does your resume say about PyTorch?", "Summarize your resume",
    "I see your resume says you know Rust", "Which computer vision projects have you built?",
    "How did you build this chatbot?", "Do you send emails?",
    "How did training get resumed?", "Do you have a resumed training run?",
    "Do you have a CD pipeline?", "Can you send me the results?",
])
def test_questions_about_the_resume_stay_with_the_clone(text):
    assert not is_request(text)


def test_no_configured_suggestion_is_mistaken_for_a_request(cfg):
    suggested = [a.question for a in cfg.ui.quick_actions]
    suggested += [q for rule in cfg.ui.follow_ups for q in rule.questions]
    assert not [q for q in suggested if is_request(q)]
    assert is_request(cfg.ui.resume_email.offer), "the offer button must start the exchange"


@pytest.mark.parametrize("text, expected", [
    ("Jane.Doe+jobs@Acme.co.uk", "jane.doe+jobs@acme.co.uk"),
    ("it's jane@acme.com.", "jane@acme.com"),
    ("<jane@acme.com>", "jane@acme.com"),
    ("jane@acme", None), ("jane@@acme.com", None), ("@acme.com", None), ("no address", None),
    ("a@acme.com, b@acme.com", None),
    ("jane@acme.com\nBcc: many@acme.com", None),
])
def test_find_address(text, expected):
    assert find_address(text) == expected


def test_message_carries_the_resume_and_only_our_words(cfg, tmp_path):
    file = tmp_path / "resume.pdf"
    file.write_bytes(b"%PDF-1.4 test")
    message = resume_mail.build_message(cfg.ui.resume_email, file, "Nikhilesh Narkhede",
                                        "sender@example.com", "reply@example.com",
                                        "jane@acme.com")
    assert message["To"] == "jane@acme.com"
    assert message["Reply-To"] == "reply@example.com"
    body = message.get_body().get_content()
    assert body.strip() == "\n".join(cfg.ui.resume_email.body)
    (attached,) = message.iter_attachments()
    assert attached.get_content_type() == "application/pdf"
    assert attached.get_filename() == cfg.ui.resume_email.attachment_name
    assert attached.get_content() == b"%PDF-1.4 test"


def test_limits_count_mailboxes_and_start_again_each_day():
    today = [date(2026, 1, 1)]
    limiter = SendLimiter(per_day=2, today=lambda: today[0])
    limiter.reserve("jane@acme.com")
    with pytest.raises(LimitReached) as same:
        limiter.reserve("Jane+again@acme.com")
    assert same.value.kind == "address"

    limiter.reserve("b@acme.com")
    with pytest.raises(LimitReached) as full:
        limiter.reserve("c@acme.com")
    assert full.value.kind == "day"

    limiter.release("b@acme.com")
    limiter.reserve("c@acme.com")
    today[0] = date(2026, 1, 2)
    limiter.reserve("jane@acme.com")


class FakeServer:
    log: list = []
    refuse = False

    def __init__(self, host, port, **_kw):
        self.log.append((type(self).__name__, host, port))

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def starttls(self, context):
        self.log.append("starttls")

    def login(self, user, password):
        self.log.append(("login", user, password))

    def send_message(self, message):
        if self.refuse:
            raise smtplib.SMTPRecipientsRefused({})
        self.log.append(("sent", message))


@pytest.mark.parametrize("port, steps", [(465, []), (587, ["starttls"])])
def test_the_password_is_only_sent_encrypted(monkeypatch, port, steps):
    log: list = []
    monkeypatch.setattr(smtplib, "SMTP_SSL", type("Ssl", (FakeServer,), {"log": log}))
    monkeypatch.setattr(smtplib, "SMTP", type("Plain", (FakeServer,), {"log": log}))
    resume_mail.send("mail", "host", port, "me", "abcd efgh\u00a0ijkl")
    assert log == [("Ssl" if port == 465 else "Plain", "host", port), *steps,
                   ("login", "me", "abcdefghijkl"), ("sent", "mail")]


def test_a_refused_recipient_is_reported_as_a_bad_address(monkeypatch):
    monkeypatch.setattr(smtplib, "SMTP_SSL",
                        type("Ssl", (FakeServer,), {"log": [], "refuse": True}))
    with pytest.raises(resume_mail.BadAddress):
        resume_mail.send("mail", "host", 465, "me", "pw")


# ---------- in the app ----------

@pytest.fixture
def mail_app(cfg, fake_index, monkeypatch, tmp_path):
    """The real app with a resume file and an account. Returns (app, sent)."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from portfolio_chatbot.config import PROJECT_ROOT
    from ui.components import resume

    st.cache_resource.clear()
    (tmp_path / cfg.ui.resume_email.file).parent.mkdir(parents=True)
    (tmp_path / cfg.ui.resume_email.file).write_bytes(b"%PDF-1.4 test")
    monkeypatch.setattr(resume, "PROJECT_ROOT", tmp_path)
    for name in ("GROQ_API_KEY", "SMTP_USER", "SMTP_PASSWORD"):
        monkeypatch.setenv(name, "me@example.com")

    sent: list = []
    monkeypatch.setattr(resume_mail, "send", lambda message, *_a: sent.append(message))

    def no_model(*_a, **_k):
        raise AssertionError("an address must never reach the graph")

    monkeypatch.setattr("ui.components.chat.run_turn", no_model)
    yield AppTest.from_file(str(PROJECT_ROOT / "ui" / "app.py"), default_timeout=120), sent
    st.cache_resource.clear()


def _say(app, text):
    app.chat_input[0].set_value(text).run()
    assert not app.exception, [str(e.value) for e in app.exception]
    return " ".join(str(m.value) for m in app.chat_message[-1].markdown)


@pytest.mark.ui
def test_the_clone_asks_for_an_address_then_sends(mail_app, cfg):
    app, sent = mail_app
    app.run()
    offer = next(b for b in app.button if b.label == cfg.ui.resume_email.offer)
    offer.click().run()
    assert not app.exception, [str(e.value) for e in app.exception]
    assert "What email address" in app.chat_message[-1].markdown[0].value
    assert "email address" in app.chat_input[0].placeholder
    assert not app.button, "no suggestions while it waits for the address"

    assert "one complete email address" in _say(app, "jane@acme")
    assert "Done" in _say(app, "jane@acme.com")
    assert [m["To"] for m in sent] == ["jane@acme.com"]
    assert app.chat_input[0].placeholder == cfg.ui.caption
    assert cfg.ui.resume_email.offer not in [b.label for b in app.button]

    assert "already went" in _say(app, "send your resume to jane@acme.com")
    _say(app, "send your resume to b@acme.com")
    assert "as many copies" in _say(app, "send your resume to c@acme.com")
    assert len(sent) == cfg.ui.resume_email.max_per_visit


@pytest.mark.ui
def test_a_failed_send_says_so_and_can_be_retried(mail_app, monkeypatch):
    app, sent = mail_app

    def down(*_a):
        raise OSError("network down")

    working = resume_mail.send
    monkeypatch.setattr(resume_mail, "send", down)
    app.run()
    assert "didn't go out" in _say(app, "send your resume to jane@acme.com")
    monkeypatch.setattr(resume_mail, "send", working)
    assert "Done" in _say(app, "send your resume to jane@acme.com")


@pytest.mark.ui
def test_another_question_leaves_the_exchange(mail_app, monkeypatch):
    app, sent = mail_app
    app.run()
    _say(app, "Can you email me your resume?")
    monkeypatch.setattr("ui.components.chat.run_turn",
                        lambda *_a, **_k: {"answer": "About projects."})
    assert _say(app, "Tell me about your projects") == "About projects."
    assert "email address" not in app.chat_input[0].placeholder
    assert not sent


@pytest.mark.ui
@pytest.mark.parametrize("missing", ["SMTP_PASSWORD", "file"])
def test_the_offer_is_hidden_until_it_can_work(mail_app, cfg, monkeypatch, tmp_path, missing):
    app, _ = mail_app
    if missing == "file":
        (tmp_path / cfg.ui.resume_email.file).unlink()
    else:
        monkeypatch.delenv(missing)
    app.run()
    assert cfg.ui.resume_email.offer not in [b.label for b in app.button]
    said = _say(app, "Can you send me a resuming?")   # and the model is not asked
    assert cfg.ui.contact.email in said and "What email address" not in said
