"""
Tests for booking a call in the chat. Nothing reaches Google: the calendar
script runs under node with a fake calendar, and the app tests replace the call
to it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from portfolio_chatbot import call_booking as cb
from portfolio_chatbot import resume_mail
from portfolio_chatbot.config import PROJECT_ROOT
from ui.components import booking

PACIFIC, EASTERN = ZoneInfo("America/Los_Angeles"), ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 24, 11, 0, tzinfo=PACIFIC)   # a Thursday


@pytest.mark.parametrize("text, day, at", [
    ("Friday at 3 PM", date(2026, 12, 25), time(15)),
    ("next friday 3:30pm", date(2027, 1, 1), time(15, 30)),
    ("tomorrow at 10", date(2026, 12, 25), time(10)),
    ("Dec 28 at noon", date(2026, 12, 28), time(12)),
    ("the 5th of January", date(2027, 1, 5), None),
    ("12/28 15:00", date(2026, 12, 28), time(15)),
    ("at 3", None, time(15)),
    ("Can we book a 30 minute call?", None, None),
    ("What did you do in May?", None, None),
    ("I have 10 projects", None, None),
    ("Feb 31", None, None),
])
def test_understands_days_and_times(text, day, at):
    wish = cb.understand(text, NOW)
    assert (wish.day, wish.at) == (day, at)


def test_a_named_time_zone_wins():
    assert cb.understand("Friday 9am EST", NOW).zone == EASTERN


def test_what_we_say_is_read_back_the_same():
    for hours in range(0, 24 * 40, 7):
        start = NOW + timedelta(hours=hours)
        wish = cb.understand(cb.say(start), NOW)
        assert (wish.day, wish.at) == (start.date(), start.time())


@pytest.mark.parametrize("text, address, name", [
    ("Jane Doe, jane@acme.com", "jane@acme.com", "Jane Doe"),
    ("I'm Jane and my email is jane@acme.com", "jane@acme.com", "Jane"),
    ("José O\u2019Neil", None, "José O'Neil"),
    ("jane@acme.com", "jane@acme.com", None),
    ("Tell me about projects", None, None),
    ("Buy now http://x.co", None, None),
])
def test_find_name(text, address, name):
    assert cb.find_name(text, address) == name


def _free(*starts):
    return cb.Openings(tuple(starts), 30, PACIFIC)


def test_match_works_in_the_visitors_time_zone():
    noon = datetime(2026, 12, 25, 12, 0, tzinfo=PACIFIC)
    start, _ = cb.match(cb.understand("Friday 3pm", NOW), _free(noon), EASTERN, 6)
    assert start == noon and start.hour == 15
    start, near = cb.match(cb.understand("Friday 3pm", NOW), _free(noon), PACIFIC, 6)
    assert start is None and near == [noon]


def test_a_full_day_offers_later_ones():
    later = datetime(2026, 12, 28, 9, 0, tzinfo=PACIFIC)
    assert cb.match(cb.understand("Friday", NOW), _free(later), PACIFIC, 6) == (None, [later])


def test_only_googles_script_address_is_called():
    with pytest.raises(ValueError):
        cb.openings("https://evil.example.com", "k")


# ---------- the script in the owner's account ----------

def _script(requests, busy=(), now=NOW, **extra):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    done = subprocess.run(
        ["node", str(PROJECT_ROOT / "tests" / "booking_script_harness.js"),
         str(PROJECT_ROOT / "integrations" / "google-calendar" / "Code.gs")],
        input=json.dumps({"now": now.timestamp() * 1000, "busy": list(busy),
                          "requests": requests, **extra}),
        capture_output=True, text=True, check=True, timeout=60,
        env={**os.environ, "TZ": "America/Los_Angeles"})
    return json.loads(done.stdout)


def _book(start, email="jane@acme.com", name="Jane"):
    return {"action": "book", "start": int(start.timestamp()), "name": name, "email": email}


def test_the_script_keeps_the_hours_the_notice_and_busy_times():
    meeting = {"start": "2026-12-25T18:15:00Z", "end": "2026-12-25T19:00:00Z"}   # 10:15 to 11
    (answer,) = _script([{"action": "free"}], [meeting])["answers"]
    starts = [datetime.fromtimestamp(s, PACIFIC) for s in answer["free"]]
    assert starts[0] == datetime(2026, 12, 24, 15, 0, tzinfo=PACIFIC), "four hours ahead"
    assert min(s.time() for s in starts) == time(9)
    assert max(s.time() for s in starts) == time(20, 30)
    assert starts[-1] <= NOW + timedelta(days=60)
    friday = {s.time() for s in starts if s.date() == date(2026, 12, 25)}
    assert time(9, 30) in friday and time(11) in friday
    assert not friday & {time(10), time(10, 30)}


def test_the_script_keeps_local_hours_when_the_clocks_change():
    before = datetime(2027, 3, 12, 12, 0, tzinfo=PACIFIC)
    (answer,) = _script([{"action": "free"}], now=before)["answers"]
    starts = [datetime.fromtimestamp(s, PACIFIC) for s in answer["free"]]
    for day in (date(2027, 3, 13), date(2027, 3, 14), date(2027, 3, 15)):
        assert min(s.time() for s in starts if s.date() == day) == time(9)


def test_the_script_books_once_and_invites_the_guest():
    slot = datetime(2026, 12, 25, 15, 0, tzinfo=PACIFIC)
    result = _script([_book(slot, name="Jane <b>http://x.co</b>"), _book(slot, "b@acme.com"),
                      _book(slot + timedelta(hours=1))])
    assert result["answers"] == [{"booked": slot.timestamp()}, {"error": "taken"},
                                 {"error": "address"}]
    (made,) = result["inserted"]
    assert made["event"]["attendees"][0]["email"] == "jane@acme.com"
    assert not set("<>/:") & set(made["event"]["summary"])
    assert made["options"] == {"sendUpdates": "all", "conferenceDataVersion": 1}


def test_the_script_refuses_strangers_bad_times_and_floods():
    slot = datetime(2026, 12, 25, 9, 0, tzinfo=PACIFIC)
    answers = _script([
        {"action": "free", "key": "wrong"}, {**_book(slot), "key": ""},
        _book(slot.replace(hour=8)), _book(slot, "a@b.co, c@d.co"), {"action": "delete"},
        *[_book(slot + timedelta(hours=i), f"p{i}@acme.com") for i in range(6)]])["answers"]
    assert [a.get("error") for a in answers] == [
        "key", "key", "taken", "request", "request", None, None, None, None, None, "limit"]


def test_an_unreadable_calendar_is_not_a_free_one():
    assert _script([{"action": "free"}], errors=[{"reason": "x"}])["answers"] == [
        {"error": "failed"}]


# ---------- in the app ----------

@pytest.fixture
def calls(cfg, fake_index, monkeypatch):
    """The app with a connected calendar. Returns (app, booked, mails, slots)."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    monkeypatch.setenv(cb.SCRIPT_URL_ENV, cb.SCRIPT_URL_PREFIX + "x")
    for name in ("GROQ_API_KEY", "SMTP_USER", "SMTP_PASSWORD", cb.SCRIPT_KEY_ENV):
        monkeypatch.setenv(name, "me@example.com")
    first = datetime.now(PACIFIC).replace(hour=9, minute=0, second=0, microsecond=0)
    slots = [first + timedelta(days=d, hours=h) for d in range(1, 9) for h in range(12)]
    booked, mails = [], []
    monkeypatch.setattr(cb, "openings", lambda *_a: _free(*slots))
    monkeypatch.setattr(cb, "book", lambda _u, _k, *what: booked.append(what))
    monkeypatch.setattr(resume_mail, "send", lambda message, *_a: mails.append(message))

    def no_model(*_a, **_k):
        raise AssertionError("a name or address must never reach the graph")

    monkeypatch.setattr("ui.components.chat.run_turn", no_model)
    monkeypatch.setattr("ui.components.report.start", lambda _cfg: None)   # it would call the script
    app = AppTest.from_file(str(PROJECT_ROOT / "ui" / "app.py"), default_timeout=120)
    yield app.run(), booked, mails, slots
    st.cache_resource.clear()


def _say(app, text):
    app.chat_input[0].set_value(text).run()
    return _last(app)


def _last(app):
    assert not app.exception, [str(e.value) for e in app.exception]
    return " ".join(str(m.value) for m in app.chat_message[-1].markdown)


@pytest.mark.ui
def test_a_time_in_the_chat_is_booked_after_a_yes(calls):
    app, booked, mails, slots = calls
    said = cb.say(slots[6])
    assert "name and email" in _say(app, f"Can we book a call {said}?")
    answer = _say(app, "Jane Doe jane@acme.com")
    assert said in answer and "Jane Doe, jane@acme.com" in answer
    assert not booked, "nothing is booked before the visitor confirms"
    next(b for b in app.button if b.label == booking.YES).click().run()
    assert "Booked" in _last(app)
    assert booked == [(slots[6], "Jane Doe", "jane@acme.com")]
    assert "Jane Doe" in mails[0].get_content() and said in mails[0]["Subject"]
    assert booking.YES not in [b.label for b in app.button]


@pytest.mark.ui
def test_free_times_are_buttons_and_the_steps_can_be_changed(calls):
    app, booked, _, slots = calls
    assert "What day and time" in _say(app, "Can we book a call?")
    app.button[0].click().run()
    assert "name and email" in _last(app)
    assert "complete email" in _say(app, "jane@acme")
    assert "what's your name" in _say(app, "jane@acme.com")
    assert "Shall I book" in _say(app, "Jane")
    assert "b@acme.com" in _say(app, "use b@acme.com instead")
    assert "Janet, b@acme.com" in _say(app, "my name is Janet")
    next(b for b in app.button if b.label == booking.CHANGE).click().run()
    assert "Shall I book" in _say(app, cb.say(slots[20]))
    _say(app, "yes")
    assert booked == [(slots[20], "Janet", "b@acme.com")]


@pytest.mark.ui
def test_details_can_come_before_or_with_the_time(calls):
    app, booked, _, slots = calls
    _say(app, "Can we book a call?")
    assert "Which day and time" in _say(app, "Jane Doe, jane@acme.com")
    assert app.button, "the free times stay on offer"
    assert "Jane Doe, jane@acme.com" in _say(app, cb.say(slots[5]))
    _say(app, "cancel")
    said = f"Book a call {cb.say(slots[7])}, b@acme.com"
    assert "what's your name" in _say(app, said)
    _say(app, "Bo Li")
    _say(app, "yes")
    assert booked == [(slots[7], "Bo Li", "b@acme.com")]


@pytest.mark.ui
def test_a_time_that_is_gone_offers_others(calls, monkeypatch):
    app, _, mails, slots = calls
    late = slots[0].replace(hour=23)
    assert "I can't do" in _say(app, f"book a call {cb.say(late)}")

    def taken(*_a):
        raise cb.BookingRefused("taken")

    monkeypatch.setattr(cb, "book", taken)
    _say(app, cb.say(slots[0]))
    _say(app, "Jane jane@acme.com")
    assert "just took that time" in _say(app, "yes")
    assert app.button and not mails


@pytest.mark.ui
@pytest.mark.parametrize("before", [[], ["next"]])
def test_another_question_leaves_the_exchange(calls, monkeypatch, before):
    app, booked, _, slots = calls
    _say(app, "Can we book a call?")
    if before:
        _say(app, cb.say(slots[3]))
    monkeypatch.setattr("ui.components.chat.run_turn",
                        lambda *_a, **_k: {"answer": "About projects."})
    assert "About projects." in _say(app, "Tell me about your projects")
    assert "About projects." in _say(app, "yes"), "a late yes must not book"
    assert not booked


@pytest.mark.ui
def test_the_link_is_the_way_out_when_the_calendar_is_down(calls, cfg, monkeypatch):
    app, *_ = calls

    def down(*_a):
        raise OSError("https://script.google.com/secret")

    monkeypatch.setattr(cb, "openings", down)
    answer = _say(app, "Can we book a call?")
    assert cfg.ui.booking.url in answer and "secret" not in answer
