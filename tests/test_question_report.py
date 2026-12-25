"""
Tests for the question report and the Book a call button. No mail leaves the
machine and no test waits for a timer to run out.
"""

from __future__ import annotations

from datetime import datetime, time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from portfolio_chatbot import question_report as qr
from portfolio_chatbot import resume_mail
from ui.components import booking

PACIFIC = ZoneInfo("America/Los_Angeles")


@pytest.mark.parametrize("answer, unanswered", [
    ("That's a great question! I don't have that detail here right now, but feel free to "
     "reach out!", True),
    ("I don\u2019t have that information right now.", True),
    ("I do not have details on that.", True),
    ("That isn't in my resume.", True),
    ("I built three RAG apps. Feel free to reach out!", False),
    ("I don't have a favourite, I enjoy both.", False),
])
def test_unanswered_is_told_apart_from_a_friendly_ending(answer, unanswered):
    assert qr.is_unanswered(answer) is unanswered


def test_the_configured_refusal_counts_as_unanswered(cfg):
    assert qr.is_unanswered(cfg.safety.refusal_message)


def test_the_email_puts_unanswered_first():
    batch = qr.Batch(entries=[(qr.ANSWERED, "Projects?"), (qr.UNANSWERED, "Salary?")],
                     visits={"a"})
    message = qr.build_message(batch, "me@example.com", "me@example.com")
    body = message.get_content()
    assert message["Subject"] == "Chatbot report: 2 questions, 1 not answered"
    assert "2 questions from 1 visit since" in body
    assert body.index("Salary?") < body.index("Projects?")


class Clock:
    """A clock the test sets, in the zone the log asks for."""
    def __init__(self, *when):
        self.now = datetime(*when, tzinfo=PACIFIC)

    def __call__(self, zone):
        return self.now.astimezone(zone)


def _log(deliver, clock=None, **kwargs):
    log = qr.QuestionLog(deliver, time(21), PACIFIC, now=clock or Clock(2026, 12, 24, 12), **kwargs)
    log._timer.cancel()
    return log


@pytest.mark.parametrize("now, due", [
    ((2026, 12, 24, 12, 0), (2026, 12, 24, 21)),
    ((2026, 12, 24, 21, 0), (2026, 12, 25, 21)),
    ((2026, 12, 31, 23, 59), (2027, 1, 1, 21)),
])
def test_the_report_is_due_at_the_next_nine_o_clock(now, due):
    assert qr.next_report(datetime(*now, tzinfo=PACIFIC), time(21)) == datetime(*due, tzinfo=PACIFIC)


def test_nine_o_clock_stays_nine_when_the_clocks_change():
    log = _log(lambda _b: None, Clock(2026, 10, 31, 21, 0))
    assert log._due.hour == 21 and log._timer.interval == 25 * 3600


def test_questions_are_batched_and_cleared_after_a_report():
    sent, clock = [], Clock(2026, 12, 24, 12)
    log = _log(sent.append, clock)
    assert log._timer.interval == 9 * 3600
    log.record("a", "one\nSubject: x", qr.ANSWERED)
    log.record("b", "y" * 9999, qr.FAILED)
    clock.now = datetime(2026, 12, 24, 20, 59, 59, tzinfo=PACIFIC)   # a second early
    log.flush()
    log._timer.cancel()
    assert log._due == datetime(2026, 12, 25, 21, tzinfo=PACIFIC), "one email an evening"
    (batch,) = sent
    assert batch.visits == {"a", "b"}
    assert batch.entries == [(qr.ANSWERED, "one Subject: x"), (qr.FAILED, "y" * qr.MAX_CHARS)]


def test_a_day_without_questions_is_reported_too():
    sent = []
    log = _log(sent.append)
    log.flush()
    log._timer.cancel()
    message = qr.build_message(sent[0], "a@b.co", "a@b.co")
    assert message["Subject"] == "Chatbot report: no questions"
    assert message.get_content().strip() == "Nobody asked a question since Thu, Dec 24, 12:00 PM PST."


def test_a_closed_log_sends_what_it_holds_then_stops():
    sent = []
    log = _log(sent.append)
    log.record("a", "one", qr.ANSWERED)
    log.close()
    timer = log._timer
    log.flush()
    log.flush()
    assert len(sent) == 1 and log._timer is timer


def test_a_failed_report_is_kept_and_tried_again(caplog):
    sent, down = [], [True]

    def deliver(batch):
        if down[0]:
            raise OSError("jane@acme.com")
        sent.append(batch)

    log = _log(deliver, retry_seconds=60)
    log.record("a", "one", qr.ANSWERED)
    log.flush()
    log._timer.cancel()
    assert log._timer.interval == 60 and "jane" not in caplog.text
    log.record("b", "two", qr.ANSWERED)
    down[0] = False
    log.flush()
    log._timer.cancel()
    assert [q for _, q in sent[0].entries] == ["one", "two"]


class Store:
    """The script's store: outlives a QuestionLog, and can be unreachable."""
    def __init__(self):
        self.entries, self.reported, self.down = {}, None, False

    def _reach(self):
        if self.down:
            raise OSError

    def keep(self, entry_id, entry):
        self._reach()
        self.entries[entry_id] = entry

    def kept(self):
        self._reach()
        return dict(self.entries), self.reported

    def forget(self, ids, reported):
        self._reach()
        for i in ids:
            self.entries.pop(i, None)
        self.reported = reported


@pytest.fixture
def at_once(monkeypatch):
    """No threads: saving happens in place and a timer is only noted down."""
    monkeypatch.setattr(qr, "_in_background", lambda work, *args: work(*args))
    monkeypatch.setattr(qr.QuestionLog, "_start", lambda self, seconds: setattr(
        self, "_timer", SimpleNamespace(interval=seconds, cancel=lambda: None)))


def _questions(batch):
    return [q for _, q in batch.entries]


def test_questions_survive_a_restart(at_once):
    sent, store = [], Store()
    _log(sent.append, store=store).record("a", "before", qr.ANSWERED)
    after = _log(sent.append, Clock(2026, 12, 24, 13), store=store)
    after.record("b", "after", qr.ANSWERED)
    after.flush()
    after._timer.cancel()
    assert _questions(sent[0]) == ["before", "after"] and sent[0].visits == {"a", "b"}
    assert sent[0].since.hour == 12
    assert not store.entries
    after.flush()
    after._timer.cancel()
    assert _questions(sent[1]) == [], "none is sent twice"


def test_a_report_missed_while_down_goes_out_on_return(at_once):
    store = Store()
    _log(lambda _b: None, store=store).record("a", "one", qr.ANSWERED)
    late = _log(lambda _b: None, Clock(2026, 12, 25, 8), store=store)
    assert late._timer.interval == 0
    store.reported = datetime(2026, 12, 24, 21, 0, 5, tzinfo=PACIFIC)
    assert _log(lambda _b: None, Clock(2026, 12, 25, 8), store=store)._timer.interval == 13 * 3600


def test_after_a_late_report_tonight_still_has_one(at_once):
    store = Store()
    store.reported = datetime(2026, 12, 23, 21, tzinfo=PACIFIC)
    log = _log(lambda _b: None, Clock(2026, 12, 25, 8), store=store)
    log.flush()
    log._timer.cancel()
    assert log._due == datetime(2026, 12, 25, 21, tzinfo=PACIFIC)


def test_the_report_goes_out_when_the_store_cannot_be_reached(at_once):
    sent, store = [], Store()
    log = _log(sent.append, store=store)
    log.record("a", "saved", qr.ANSWERED)
    store.down = True
    log.record("a", "not saved", qr.ANSWERED)
    log.flush()
    log._timer.cancel()
    store.down = False
    log.flush()
    log._timer.cancel()
    assert [_questions(b) for b in sent] == [["saved", "not saved"], []]
    assert not store.entries


def test_the_store_speaks_to_the_script(monkeypatch):
    """Both sides together: what Python sends is what Code.gs accepts."""
    from portfolio_chatbot import question_store
    from tests.test_call_booking import _script

    asked = []
    monkeypatch.setattr(question_store, "ask_script", lambda _url, request: (
        asked.append(request), _script(asked)["answers"][-1])[1])
    store = question_store.ScriptStore("https://script.google.com/x", "k")
    entry = qr.Entry(datetime(2026, 12, 24, 12, tzinfo=PACIFIC), "a", qr.UNANSWERED, "Salary? \u00e9")
    store.keep("0" * 32, entry)
    assert store.kept() == ({"0" * 32: entry}, None)
    store.forget(["0" * 32, "KEY"], entry.asked)
    assert store.kept() == ({}, entry.asked)


def test_the_script_keeps_a_limited_number_and_guards_its_key():
    from tests.test_call_booking import _script

    entry = {"question": "x"}
    result = _script([{"action": "kept", "key": "wrong"}, {"action": "keep", "id": "EY", "entry": entry},
                      {"action": "keep", "id": "0" * 32, "entry": {"question": "x" * 3000}},
                      *({"action": "keep", "id": f"{i:032x}", "entry": entry} for i in range(301))])
    answers = result["answers"]
    assert answers[:3] == [{"error": "key"}, {"error": "request"}, {"error": "request"}]
    assert answers[-2] == {"kept": f"{299:032x}"} and answers[-1] == {"error": "full"}
    assert result["store"]["KEY"] == "k"


def test_a_flood_is_counted_not_kept():
    sent = []
    log = _log(sent.append)
    for i in range(qr.MAX_QUESTIONS + 5):
        log.record("a", str(i), qr.ANSWERED)
    log.flush()
    log._timer.cancel()
    assert sent[0].dropped == 5
    assert f"{qr.MAX_QUESTIONS + 5} questions" in qr.build_message(sent[0], "a@b.co", "a@b.co")["Subject"]


@pytest.mark.parametrize("text", [
    "Can we book a call?", "I'd like to schedule a 30 minute interview", "set up a quick video call",
    "Can we hop on a call next week?", "Are you available for an interview?",
    "When are you free to talk?", "today 7pm book", "okay schemt meeting now", "sunday 11:00 AM",
    "jane@acme.com lets schedule a meet", "Can I know when are you free",
    "I want to meet you and talk to you?",
])
def test_asking_for_a_call(text):
    assert booking.is_request(text)


@pytest.mark.parametrize("text", [
    "How did you build Chat with YouTube Videos?", "Did you schedule meetings with clients?",
    "Have you built a tool to book a call?", "When are you available to start?",
    "Can you set up a chat bot?", "What is your current role?", "When are you free to start?",
    "Let's talk about your projects", "How do you meet deadlines by Friday?",
    "Tell me about the scheduled call feature", "What did you do in May 2024?",
    "How do function calling and tool calls work?",
])
def test_other_questions_stay_with_the_clone(text):
    assert not booking.is_request(text)


# ---------- in the app ----------

LINK = "https://calendar.example.com/me"


@pytest.fixture
def full_app(cfg, fake_index, monkeypatch):
    """The app with a booking link and a mail account. Returns (app, reports)."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from portfolio_chatbot import config
    from ui.components import report

    st.cache_resource.clear()
    ui = cfg.ui.model_copy(update={"booking": cfg.ui.booking.model_copy(update={"url": LINK})})
    booked = cfg.model_copy(update={"ui": ui})
    monkeypatch.setattr(config, "load_config", lambda *_a, **_k: booked)
    for name in ("GROQ_API_KEY", "SMTP_USER", "SMTP_PASSWORD"):
        monkeypatch.setenv(name, "me@example.com")
    monkeypatch.setattr(resume_mail, "send", lambda *_a: None)
    monkeypatch.setattr("ui.components.chat.run_turn",
                        lambda *_a, **_k: {"answer": "I built TrustGate."})
    reported: list = []

    class Log:
        def close(self):
            pass

        def record(self, _visit, question, outcome):
            reported.append((question, outcome))

    monkeypatch.setattr(report, "_log", lambda *_a: Log())
    app = AppTest.from_file(str(config.PROJECT_ROOT / "ui" / "app.py"), default_timeout=120)
    yield app, reported
    st.cache_resource.clear()


def _page(app):
    assert not app.exception, [str(e.value) for e in app.exception]
    return " ".join(str(m.value) for m in app.markdown)


@pytest.mark.ui
def test_a_question_is_reported_and_backed_up(full_app, cfg):
    app, reported = full_app
    assert cfg.ui.question_report.notice in _page(app.run())
    page = _page(app.chat_input[0].set_value("What did you build?").run())
    assert reported == [("What did you build?", qr.ANSWERED)]
    assert "github.com/nikhileshnarkhede/TrustGate" in page
    assert page.count(LINK) >= 3, "in the panel, in the bar and under the answer"

    # Still there after another turn redraws the history.
    assert 'class="proof"' in _page(app.chat_input[0].set_value("Can we book a call?").run())


@pytest.mark.ui
def test_call_and_resume_turns_are_neither_answered_nor_reported(full_app):
    app, reported = full_app
    app.run()
    app.chat_input[0].set_value("Can we book a call?").run()
    assert LINK in app.chat_message[-1].markdown[0].value
    app.chat_input[0].set_value("send your resume to jane@acme.com").run()
    _page(app)
    assert reported == []


@pytest.mark.ui
def test_nothing_shows_until_it_is_set_up(cfg, fake_index, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from portfolio_chatbot import config

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)
    page = _page(AppTest.from_file(str(config.PROJECT_ROOT / "ui" / "app.py"),
                                   default_timeout=120).run())
    assert cfg.ui.question_report.notice not in page
    if not cfg.ui.booking.url:
        assert cfg.ui.booking.label not in page
