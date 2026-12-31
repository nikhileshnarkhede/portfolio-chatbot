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
MEET = "https://meet.google.com/abc-defg-hij"
NOW = datetime(2026, 12, 24, 11, 0, tzinfo=PACIFIC)   # a Thursday


@pytest.mark.parametrize("text, day, at", [
    ("Friday at 3 PM", date(2026, 12, 25), time(15)),
    ("next friday 3:30pm", date(2027, 1, 1), time(15, 30)),
    ("tomorrow at 10", date(2026, 12, 25), time(10)),
    ("Dec 28 at noon", date(2026, 12, 28), time(12)),
    ("the 5th of January", date(2027, 1, 5), None),
    ("12/28 15:00", date(2026, 12, 28), time(15)),
    ("at 3", None, time(15)),
    ("Friday at 11.30 a.m", date(2026, 12, 25), time(11, 30)),   # as the microphone writes it
    ("tomorrow at 2.30", date(2026, 12, 25), time(14, 30)),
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


@pytest.mark.parametrize("text, wanted", [
    ("Look a call.", True), ("Can I book a car with you?", True), ("Schedule a cole tomorrow", True),
    ("I booked a call yesterday", False), ("Did you look at call centers?", False),
    ("What is your career goal?", False),
])
def test_a_misheard_request_for_a_call_still_starts_booking(text, wanted):
    assert booking.is_request(text) is wanted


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
    assert result["answers"] == [{"booked": slot.timestamp(), "meet": MEET}, {"error": "taken"},
                                 {"error": "address"}]
    (made,) = result["live"].values()
    assert made["attendees"][0]["email"] == "jane@acme.com"
    assert result["inserted"][0]["options"]["sendUpdates"] == "all"
    assert made["conferenceData"]["createRequest"]["conferenceSolutionKey"]["type"] == "hangoutsMeet"
    assert not set("<>/:") & set(made["summary"])


def test_without_a_meet_link_nothing_stays_booked():
    slot = datetime(2026, 12, 25, 15, 0, tzinfo=PACIFIC)
    late = _script([_book(slot)], meetAfter=2)
    assert late["answers"][0]["meet"] == MEET and "e0" in late["live"]
    never = _script([_book(slot)], noMeet=True)
    assert never["answers"] == [{"error": "meet"}] and never["live"] == {}
    assert "TODAY" not in never["store"], "the visitor can try again"


def test_the_script_tries_again_when_google_is_asked_too_fast():
    slot = datetime(2026, 12, 25, 15, 0, tzinfo=PACIFIC)
    busy = _script([_book(slot)], tooFast=2)
    assert busy["answers"][0]["meet"] == MEET
    (made,) = busy["live"].values()
    assert made["attendees"][0]["email"] == "jane@acme.com"
    stuck = _script([_book(slot)], tooFast=99)
    assert stuck["answers"] == [{"error": "failed"}] and stuck["live"] == {}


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
    monkeypatch.setattr(cb, "book", lambda _u, _k, *what: booked.append(what) or MEET)
    monkeypatch.setattr(resume_mail, "send", lambda message, *_a: mails.append(message))

    def no_model(*_a, **_k):
        raise AssertionError("a name or address must never reach the graph")

    monkeypatch.setattr("ui.components.chat.run_turn", no_model)
    for name in ("start", "record"):   # they would call the script
        monkeypatch.setattr(f"ui.components.report.{name}", lambda *_a: None)
    app = AppTest.from_file(str(PROJECT_ROOT / "ui" / "app.py"), default_timeout=120)
    yield app.run(), booked, mails, slots
    st.cache_resource.clear()


def _say(app, text):
    app.chat_input[0].set_value(text).run()
    return _last(app)


def _code(mails):
    """The code in the newest email."""
    return mails[-1]["Subject"].split()[0]


def _last(app):
    assert not app.exception, [str(e.value) for e in app.exception]
    return " ".join(str(m.value) for m in app.chat_message[-1].markdown)


@pytest.mark.ui
def test_a_call_is_booked_with_the_code_from_the_email(calls):
    app, booked, mails, slots = calls
    said = cb.say(slots[6])
    assert "name and email" in _say(app, f"Can we book a call {said}?")
    answer = _say(app, "Jane Doe jane@acme.com")
    assert said in answer and "Jane Doe, jane@acme.com" in answer and "Google Meet" in answer
    (mail,) = mails
    assert mail["To"] == "jane@acme.com" and "Jane" not in mail.as_string(), "nothing they typed"
    assert _code(mails) not in answer
    assert "6-digit code" in _say(app, "yes") and len(mails) == 1
    assert not booked, "a yes is no proof"
    assert "Booked" in _say(app, _code(mails)) and MEET in _last(app)
    assert booked == [(slots[6], "Jane Doe", "jane@acme.com")]
    notice = mails[-1]
    assert "Jane Doe" in notice.get_content() and said in notice["Subject"]
    assert MEET in notice.get_content()
    assert not {booking.RESEND, booking.CHANGE} & {b.label for b in app.button}

    # The address is proven, so a second call in this visit needs only a yes.
    _say(app, f"Book a call {cb.say(slots[8])}, jane@acme.com")
    assert "Shall I book" in _say(app, "Jane") and len(mails) == 2
    next(b for b in app.button if b.label == booking.YES).click().run()
    assert len(booked) == 2


@pytest.mark.ui
def test_free_times_are_buttons_and_the_steps_can_be_changed(calls):
    app, booked, mails, slots = calls
    assert "What day and time" in _say(app, "Can we book a call?")
    app.button[0].click().run()
    assert "name and email" in _last(app)
    assert "complete email" in _say(app, "jane@acme")
    assert "what's your name" in _say(app, "jane@acme.com")
    assert not mails
    _say(app, "Jane")
    first = _code(mails)
    assert "b@acme.com" in _say(app, "use b@acme.com instead") and mails[-1]["To"] == "b@acme.com"
    assert "Janet, b@acme.com" in _say(app, "my name is Janet")
    if first != _code(mails):
        assert "isn't the code" in _say(app, first), "a code proves only its own address"
    next(b for b in app.button if b.label == booking.CHANGE).click().run()
    assert "6-digit code" in _say(app, cb.say(slots[20]))
    assert len(mails) == 2, "a new time or name needs no new code"
    _say(app, _code(mails))
    assert booked == [(slots[20], "Janet", "b@acme.com")]


@pytest.mark.ui
def test_details_can_come_before_or_with_the_time(calls):
    app, booked, mails, slots = calls
    _say(app, "Can we book a call?")
    assert "Which day and time" in _say(app, "Jane Doe, jane@acme.com")
    assert app.button, "the free times stay on offer"
    assert "Jane Doe, jane@acme.com" in _say(app, cb.say(slots[5]))
    _say(app, "cancel")
    said = f"Book a call {cb.say(slots[7])}, b@acme.com"
    assert "what's your name" in _say(app, said)
    _say(app, "Bo Li")
    code = _code(mails)
    _say(app, f"it's {code[:3]} {code[3:]}")
    assert booked == [(slots[7], "Bo Li", "b@acme.com")]


def _wrong(code):
    return f"{(int(code) + 1) % 10**6:06}"


@pytest.mark.ui
def test_a_code_stops_working_after_a_while_or_too_many_tries(calls, monkeypatch):
    app, booked, mails, slots = calls
    _say(app, f"Book a call {cb.say(slots[7])}, b@acme.com")
    _say(app, "Bo Li")
    for _ in range(booking.CODE_TRIES):
        assert "isn't the code" in _say(app, _wrong(_code(mails)))
    assert "too many tries" in _say(app, _code(mails))
    next(b for b in app.button if b.label == booking.RESEND).click().run()
    monkeypatch.setattr(booking, "CODE_MINUTES", -1)
    assert "expired" in _say(app, _code(mails))
    monkeypatch.setattr(booking, "CODE_MINUTES", 10)
    assert "6-digit" in _say(app, "I didn't get it?") and len(mails) == booking.CODES_PER_ADDRESS
    assert "can't email more codes" in _say(app, "send a new code")
    assert not booked and len(mails) == booking.CODES_PER_ADDRESS


@pytest.mark.ui
def test_an_address_the_mail_server_refuses_is_asked_again(calls, monkeypatch):
    app, booked, mails, slots = calls

    def refuse(*_a):
        raise resume_mail.BadAddress("b@acme.com")

    _say(app, f"Book a call {cb.say(slots[7])}")
    with monkeypatch.context() as down:
        down.setattr(resume_mail, "send", refuse)
        assert "didn't accept that address" in _say(app, "Bo Li b@acme.com")
    assert "Bo Li, c@acme.com" in _say(app, "c@acme.com")
    _say(app, _code(mails))
    assert booked == [(slots[7], "Bo Li", "c@acme.com")]


@pytest.mark.ui
def test_only_google_meet_is_offered(calls, monkeypatch):
    app, booked, mails, slots = calls
    assert _say(app, "Can we do a Zoom call?").startswith(booking.MEET_ONLY)
    assert _say(app, f"by phone, {cb.say(slots[2])}").startswith(booking.MEET_ONLY)
    answer = _say(app, "Jane jane@acme.com")
    assert "Google Meet" in answer
    assert _say(app, "can we use Zoom instead?").startswith(booking.MEET_ONLY)
    assert len(mails) == 1 and not booked

    def no_link(*_a):
        raise cb.BookingRefused("meet")

    monkeypatch.setattr(cb, "book", no_link)
    assert "nothing is booked" in _say(app, _code(mails))


def _hidden(app):
    return [b for b in app.button if b.key == "start_booking_button"]


@pytest.mark.ui
def test_the_book_a_call_button_starts_in_the_chat(calls, cfg):
    app, booked, mails, _ = calls
    assert cfg.ui.booking.url in " ".join(str(m.value) for m in app.markdown), "the way out stays"
    _hidden(app)[0].click().run()
    assert "What day and time" in _last(app)
    assert not booked and not mails


@pytest.mark.ui
def test_without_a_mail_account_the_link_is_given(calls, cfg, monkeypatch):
    app, booked, *_ = calls
    monkeypatch.delenv("SMTP_PASSWORD")
    assert cfg.ui.booking.url in _say(app, "Can we book a call?") and not booked
    assert not _hidden(app), "the button opens the page then"


@pytest.mark.ui
def test_a_time_that_is_gone_offers_others(calls, monkeypatch):
    app, booked, mails, slots = calls
    late = slots[0].replace(hour=23)
    assert "I can't do" in _say(app, f"book a call {cb.say(late)}")

    def taken(*_a):
        raise cb.BookingRefused("taken")

    _say(app, cb.say(slots[0]))
    _say(app, "Jane jane@acme.com")
    with monkeypatch.context() as gone:
        gone.setattr(cb, "book", taken)
        assert "just took that time" in _say(app, _code(mails))
    assert app.button and not booked
    assert "Shall I book" in _say(app, cb.say(slots[3])), "the address is proven already"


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
def test_the_model_is_never_asked_whether_a_call_is_booked(calls):
    app, booked, mails, slots = calls   # the `calls` fixture fails if the model is asked
    for asked in ("I have not received invte link", "google meet link", "Is booking done?"):
        assert _say(app, asked).startswith(booking.NOT_BOOKED) and app.button
    assert "What day and time" not in _say(app, cb.say(slots[4]))
    assert "name and email" in _say(app, "done")
    assert "6-digit code" in _say(app, "Jane jane@acme.com")
    assert "isn't booked yet" in _say(app, "is it booked?")
    assert "6-digit code" in _say(app, "done") and len(mails) == 1 and not booked
    assert "Booked" in _say(app, _code(mails))
    again = _say(app, "send me the invite link")
    assert cb.say(slots[4]) in again and MEET in again and "jane@acme.com" in again
    assert len(booked) == 1


@pytest.mark.ui
def test_the_link_is_the_way_out_when_the_calendar_is_down(calls, cfg, monkeypatch):
    app, *_ = calls

    def down(*_a):
        raise OSError("https://script.google.com/secret")

    monkeypatch.setattr(cb, "openings", down)
    answer = _say(app, "Can we book a call?")
    assert cfg.ui.booking.url in answer and "secret" not in answer
