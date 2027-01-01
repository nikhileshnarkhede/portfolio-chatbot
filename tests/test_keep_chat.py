"""
Tests for emailing a visitor the chat, remembering them, and the learning log.
Nothing reaches Google or a mail server: the script runs under node, or is a dict.
"""

from __future__ import annotations

import json
import re
import time as clock
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage

from portfolio_chatbot import call_booking as cb
from portfolio_chatbot import chat_copy, resume_mail
from portfolio_chatbot import learning_log as ll
from portfolio_chatbot.config import PROJECT_ROOT
from portfolio_chatbot.owner_script import LOG, REMEMBER, OwnerScript
from ui.components import codes, keep
from tests.test_call_booking import NOW, _script

PACIFIC = ZoneInfo("America/Los_Angeles")
ID = "a" * 32


# ---------- which messages are about keeping the chat ----------

@pytest.mark.parametrize("text, wants", [
    ("Email me a copy of this chat", {keep.COPY}),
    ("can you send me this conversation?", {keep.COPY}),
    ("Email me a copy of this chat and remember me for next time", {keep.COPY, keep.SAVE}),
    ("Remember me for next time", {keep.SAVE}),
    ("I've been here before", {keep.OPEN}),
    ("Do you remember me?", {keep.OPEN}),
    ("Forget me", {keep.FORGET}),
    ("Can you email me this questions conversation we had?", {keep.COPY}),
    ("can you e mail me the whole conversion please", {keep.COPY}),
    ("Okay, can you email me the disconversation we had?", {keep.COPY}),
    ("Could I get a transcript of our chat?", {keep.COPY}),
    ("I'd like to have a copy of this", {keep.COPY}),
    ("Send me these questions and answers", {keep.COPY}),
    ("send all of this to my email", {keep.COPY}),
    ("Email me everything we talked about", {keep.COPY}),
    ("Save this chat", {keep.COPY}),
    ("I want you to remember me", {keep.SAVE}),
    ("Will you remember me next time?", {keep.SAVE}),
    ("Can you save this for next time?", {keep.SAVE}),
    ("We talked last week", {keep.OPEN}),
    ("I was here yesterday", {keep.OPEN}),
    ("Do you know who I am?", {keep.OPEN}),
    ("Can you please forget everything about me", {keep.FORGET}),
    ("Delete my data", {keep.FORGET}),
    ("Email me your resume", set()),
    ("Send me the link to your chat project", set()),
    ("Send me details about your chatbot", set()),
    ("Can you share the interview questions you were asked?", set()),
    ("Can we have a conversation about your projects?", set()),
    ("I want to have a chat", set()),
    ("Have you built the full chat app?", set()),
    ("Can you get an interview this week?", set()),
    ("What data did you remove?", set()),
    ("What is your email?", set()),
    ("Do you remember your first project?", set()),
    ("How does your chatbot remember the conversation?", set()),
    ("Have you built a chat app?", set()),
])
def test_wants(text, wants):
    assert keep._wants(text) == wants


# ---------- the email ----------

def test_the_copy_leaves_out_addresses_and_codes_and_reads_well():
    transcript = [
        {"role": "user", "content": "Your projects?"},
        {"role": "assistant", "content": "**Two**: [TrustGate](https://x.co/t)\n\n| Need | Fit |\n|---|---|\n| RAG | Yes |"},
        {"role": "user", "content": "jane@acme.com", "kind": "booking"},
        {"role": "assistant", "content": "I emailed a code", "kind": "keep"}]
    message = chat_copy.build_message(transcript, "s", ["Hi"], ["Bye"], "N", "me@example.com",
                                      "me@example.com", "jane@acme.com")
    body = message.get_content()
    assert "TrustGate (https://x.co/t)" in body and "Need | Fit\nRAG | Yes" in body
    assert "**" not in body and "---|" not in body
    assert "jane@acme.com" not in body and "code" not in body


# ---------- the script in the owner's account ----------

def test_the_script_says_what_it_can_do_and_makes_its_sheet_in_setup():
    assert _script([{"action": "about"}])["answers"] == [{"can": ["people"]}]
    done = _script([{"action": "about"}], setup=True)
    assert done["answers"] == [{"can": ["people", "log"]}]
    assert done["sheet"][0][0] == "Time" and done["store"]["KEY"] == "k", "the key stays"


def test_each_person_has_a_spreadsheet_with_a_row_for_each_question():
    def rows(*questions):
        return [[q, "A", NOW.timestamp()] for q in questions]

    done = _script([
        {"action": "remember", "id": ID, "email": "Jane@Acme.com", "note": {}, "rows": rows("=1+1", "Two")},
        {"action": "remember", "id": "b" * 32, "email": "bob@x.co", "note": {}, "rows": rows("Hi")},
        {"action": "remember", "id": ID, "note": {}, "rows": rows("Three")},
        {"action": "remember", "id": ID, "email": "jane@acme.com", "note": {}, "rows": rows("Later")}])
    folder, jane, bob = done["files"].values()
    assert folder["name"] == "Chatbot visitors" and jane["parents"] == bob["parents"] == ["f1"]
    assert jane["name"] == "jane@acme.com" and bob["name"] == "bob@x.co"
    assert jane["rows"][0] == ["Question", "AI reply", "Time"]
    assert [r[0] for r in jane["rows"][1:]] == ["=1+1", "Two", "Three", "Later"] and len(bob["rows"]) == 2
    assert jane["rows"][1][1] == "A" and jane["rows"][1][2].startswith("2026-12-24")


@pytest.mark.parametrize("how", ["trash", "delete", "forget me"])
def test_a_deleted_person_stays_deleted_until_they_ask_again(how):
    ask = {"action": "remember", "id": ID, "note": {}, "rows": [["Q", "A", 1]]}
    first = _script([{**ask, "email": "jane@acme.com"}])
    files, asks = first["files"], [{"action": "recall", "id": ID}, ask, {**ask, "email": "jane@acme.com"}]
    if how == "trash":
        files["f2"]["trashed"] = True
    elif how == "delete":
        del files["f2"]
    else:
        asks.insert(0, {"action": "unremember", "id": ID})
    done = _script(asks, store=first["store"], files=files)
    assert done["answers"][-3:] == [{"note": None}, {"remembered": False}, {"remembered": True}]
    assert sum(f["name"] == "jane@acme.com" and not f.get("trashed") for f in done["files"].values()) == 1


def test_a_failed_deletion_can_be_tried_again():
    first = _script([{"action": "remember", "id": ID, "email": "jane@acme.com", "note": {}}])
    down = _script([{"action": "unremember", "id": ID}], store=first["store"], files=first["files"],
                   driveDown=True)
    assert down["answers"] == [{"error": "failed"}] and "f2" in down["files"]
    again = _script([{"action": "unremember", "id": ID}], store=down["store"], files=down["files"])
    assert again["answers"] == [{"forgotten": True}] and list(again["files"]) == ["f1"]


def test_the_script_keeps_returns_and_deletes_a_note():
    note = {"role": "ML engineer"}
    answers = _script([
        {"action": "remember", "id": ID, "email": "jane@acme.com", "note": note}, {"action": "recall", "id": ID},
        {"action": "kept"}, {"action": "unremember", "id": ID}, {"action": "recall", "id": ID},
        {"action": "recall", "id": "KEY"}, {"action": "remember", "id": "../KEY", "note": note},
        {"action": "remember", "id": ID, "note": {"x": "y" * 4000}}])["answers"]
    assert answers[1] == {"saved": NOW.timestamp(), "note": note}
    assert answers[2]["questions"] == {}, "a note is not a question"
    assert answers[4] == answers[5] == {"note": None}
    assert answers[6] == answers[7] == {"error": "request"}


def test_old_people_expire_and_the_oldest_make_room():
    def kept(days, file):
        return json.dumps({"saved": NOW.timestamp() - days * 86400, "note": {}, "file": file})

    store = {f"V{i:032x}": kept(i / 10, f"p{i}") for i in range(1, 201)} | {"V" + "f" * 32: kept(181, "old")}
    files = {json.loads(v)["file"]: {"name": "x", "rows": []} for v in store.values()}
    assert "old" not in _script([{"action": "about"}], store=store, files=files)["files"]
    done = _script([{"action": "recall", "id": "f" * 32},
                    {"action": "remember", "id": ID, "email": "jane@acme.com", "note": {}}],
                   store=store, files=files)
    assert done["answers"][0] == {"note": None}
    assert "old" not in done["files"] and "p200" not in done["files"] and "p199" in done["files"]
    notes = [k for k in done["store"] if k.startswith("V")]
    assert len(notes) == 200 and f"V{200:032x}" not in notes and "V" + "f" * 32 not in notes


def test_the_script_logs_answers_and_votes():
    entry = {"asked": NOW.timestamp(), "visit": "v", "question": "=1+1", "answer": "A", "topic": "t",
             "outcome": "answered"}
    week = NOW.timestamp() - 7 * 86400
    done = _script([
        {"action": "log", "id": ID, "entry": entry}, {"action": "log", "id": "b" * 32, "entry": entry},
        {"action": "vote", "id": ID, "vote": "no"}, {"action": "vote", "id": "c" * 32, "vote": "no"},
        {"action": "vote", "id": ID, "vote": "maybe"}, {"action": "logged", "since": week},
        {"action": "weekly_sent", "at": NOW.timestamp()}, {"action": "logged", "since": NOW.timestamp() + 60}],
        setup=True)
    answers = done["answers"]
    assert answers[2] == {"voted": True} and answers[3] == answers[4] == {"error": "request"}
    assert [row[2:] for row in answers[5]["rows"]] == [["=1+1", "A", "t", "answered", "no"],
                                                       ["=1+1", "A", "t", "answered"]]
    assert answers[5]["weekly"] == 0
    assert answers[7] == {"rows": [], "weekly": NOW.timestamp()}


def test_the_script_may_open_only_files_it_made():
    manifest = json.loads((PROJECT_ROOT / "integrations/google-calendar/appsscript.json").read_text())
    scopes = {s.rsplit("/", 1)[1] for s in manifest["oauthScopes"]}
    assert scopes == {"calendar.freebusy", "calendar.events.owned", "drive.file"}


def test_an_older_script_offers_nothing(monkeypatch):
    script = OwnerScript("u", "k")
    script.check()
    assert not script.can(REMEMBER) and not script.can(LOG)


def test_the_address_is_scrambled_with_the_key():
    one, other = OwnerScript("u", "k1"), OwnerScript("u", "k2")
    assert one.note_id("Jane@Acme.com ") == one.note_id("jane@acme.com") != other.note_id("jane@acme.com")
    assert re.fullmatch("[0-9a-f]{32}", one.note_id("jane@acme.com"))


# ---------- what the owner learns ----------

@pytest.mark.parametrize("text, kept", [
    ("Write to jane@acme.com or +1 (508) 555-0199", "Write to [email] or [phone]"),
    ("My name is Jane Doe, hi", "My name is [name], hi"),
    ("I'm Jane from Acme", "I'm [name] from Acme"),
    ("I'm hiring for ML in 2024-2026", "I'm hiring for ML in 2024-2026"),
    ("See https://doi.org/10.1007/s12008-026-02637-y", "See https://doi.org/10.1007/s12008-026-02637-y"),
    ("Mail me@example.com", "Mail me@example.com"),
])
def test_contacts_are_taken_out(text, kept):
    assert ll.without_contacts(text, "me@example.com") == kept


def _row(question, visit="a", outcome="answered", helpful="", answer="An answer."):
    return ll.Row("2026-12-24 11:00:00", visit, question, answer, "projects", outcome, helpful)


def test_the_weekly_email_shows_repeats_and_weak_answers():
    rows = [_row("What projects have you built?"), _row("Which projects did you build, built with LLMs?", "b"),
            _row("What projects have you built", "c"), _row("What projects have you built", "c"),
            _row("Salary?", outcome="unanswered"), _row("Your papers?", helpful="no", answer="Bad one")]
    assert ll.repeated(rows) == [(2, "What projects have you built?")]
    message = ll.weekly_email(rows, "me@example.com", "me@example.com")
    body = message.get_content()
    assert "6 questions, 2 to improve" in message["Subject"] and "2x What projects" in body
    assert body.index("Your papers?") < body.index("Salary?") and "Bad one" in body
    assert "Nothing changes by itself" in body
    ll.weekly_email([], "me@example.com", "me@example.com")


SUNDAY = datetime(2026, 12, 27, 21, 0, 5, tzinfo=PACIFIC)


@pytest.mark.parametrize("now, last, due", [
    (SUNDAY, SUNDAY - timedelta(days=7), True),
    (SUNDAY + timedelta(days=1), SUNDAY - timedelta(days=7), True),   # the app was down on Sunday
    (SUNDAY + timedelta(days=1), SUNDAY, False),
    (SUNDAY - timedelta(hours=1), SUNDAY - timedelta(days=7), False),
])
def test_the_weekly_moment(now, last, due):
    assert ll.is_due(now, last, "sunday", time(21)) is due


def test_the_first_weekly_email_waits_for_its_day_and_goes_out_once(monkeypatch):
    sheet, sent = {"rows": [["2026-12-24 11:00:00", "a", "Q?", "A", "t", "answered"]], "weekly": 0}, []

    def ask(self, action, **fields):
        if action == "weekly_sent":
            sheet["weekly"] = fields["at"]
        return dict(sheet)

    monkeypatch.setattr(OwnerScript, "ask", ask)
    script = OwnerScript("u", "k")
    evenings = [SUNDAY + timedelta(days=d) for d in range(-2, 8)]
    due = [e.day for e in evenings if ll.send_if_due(script, e, "sunday", time(21), sent.append)]
    assert due == [27, 3] and sent[0][0].question == "Q?" and sent[0][0].helpful == ""


# ---------- the page ----------

@pytest.fixture
def page(cfg, fake_index, monkeypatch):
    """The app with a script that has everything. Returns (open, kept, mails, prompts)."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    monkeypatch.setenv(cb.SCRIPT_URL_ENV, cb.SCRIPT_URL_PREFIX + "x")
    for name in ("GROQ_API_KEY", "SMTP_USER", "SMTP_PASSWORD", cb.SCRIPT_KEY_ENV):
        monkeypatch.setenv(name, "me@example.com")
    kept, mails, turns = {"notes": {}, "chats": {}, "log": {}, "votes": {}}, [], []

    def ask(self, action, **f):
        if action == "about":
            return {"can": ["people", "log"]}
        if action == "remember":
            if not f["email"] and f["id"] not in kept["notes"]:
                return {"remembered": False}
            kept["notes"][f["id"]] = f["note"]
            if f["email"]:
                kept["chats"].setdefault(f["id"], [f["email"]])
            kept["chats"][f["id"]] += [(q, a) for q, a, _at in f["rows"]]
            return {"remembered": True}
        elif action == "recall":
            note = kept["notes"].get(f["id"])
            return {"note": note, "saved": NOW.timestamp()} if note else {"note": None}
        elif action == "unremember":
            kept["notes"].pop(f["id"], None)
            kept["chats"].pop(f["id"], None)
        elif action == "log":
            kept["log"][f["id"]] = f["entry"]
        elif action == "vote":
            kept["votes"][f["id"]] = f["vote"]
        return {}

    def run_turn(_cfg, question, **more):
        assert "@" not in question, "an address must never reach the graph"
        turns.append((question, more))
        return {"answer": "I built TrustGate.", "route": {"rule_name": "skills"}}

    asked_model = kept["model"] = []

    class Model:
        def invoke(self, prompt):
            message = prompt.split("Message: ")[1].split("\n")[0]
            asked_model.append(message)
            return AIMessage(content="COPY" if "disco version" in message else "NONE")

    monkeypatch.setattr(keep, "build_llm", lambda *_a: Model())
    monkeypatch.setattr(OwnerScript, "ask", ask)
    monkeypatch.setattr(resume_mail, "send", lambda message, *_a: mails.append(message))
    monkeypatch.setattr("ui.components.chat.run_turn", run_turn)
    for name in ("start", "record"):
        monkeypatch.setattr(f"ui.components.report.{name}", lambda *_a: None)

    def visit():
        app = AppTest.from_file(str(PROJECT_ROOT / "ui" / "app.py"), default_timeout=120).run()
        clock.sleep(0.1)   # the script is asked in the background
        return app.run()

    yield visit, kept, mails, turns
    st.cache_resource.clear()


def _say(app, text):
    app.chat_input[0].set_value(text).run()
    return _last(app)


def _last(app):
    assert not app.exception, [str(e.value) for e in app.exception]
    return " ".join(str(m.value) for m in app.chat_message[-1].markdown)


def _click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    return _last(app)


def _code(mails):
    return mails[-1]["Subject"].split()[0]


def _labels(app):
    return {b.label for b in app.button} | {c.label for c in app.checkbox}


@pytest.mark.ui
def test_one_code_covers_the_copy_and_the_note_and_they_are_known_next_time(page, cfg):
    visit, kept, mails, turns = page
    app, text = visit(), cfg.ui.keep_chat
    assert text.returning in _labels(app)
    _say(app, "Hi, I'm Jane from Acme. Your skills?")
    _say(app, "Your projects?")
    assert text.copy_label not in _labels(app), "not before a few questions"
    _say(app, "Your papers?")
    assert "Acme" in turns[-1][1]["visitor"] and "TrustGate" in turns[-1][1]["visitor"]
    for box in app.checkbox:
        box.check()
    assert "email address" in _click(app, "Continue")
    assert "6-digit code" in _say(app, "jane@acme.com") and len(mails) == 1
    assert "keep your chat" in mails[0]["Subject"] and not kept["notes"]
    answer = _say(app, _code(mails))
    assert "copy of this chat" in answer and "with Acme" in answer and "TrustGate" in answer

    copy = mails[-1]
    body = copy.get_body().get_content()
    assert copy["To"] == "jane@acme.com" and "Your papers?" in body and "I built TrustGate." in body
    assert "6-digit" not in body
    (note,) = kept["notes"].values()
    assert note["company"] == "Acme"
    (chat,) = kept["chats"].values()
    assert chat[0] == "jane@acme.com" and [q for q, _ in chat[1:]] == [
        "Hi, I'm Jane from Acme. Your skills?", "Your projects?", "Your papers?"]
    assert chat[1][1] == "I built TrustGate."
    assert text.copy_label not in _labels(app), "offered once"
    asked = len(turns)

    again = visit()
    assert "Which email" in _click(again, text.returning)
    _say(again, "jane@acme.com")
    assert "don't have anything" not in _last(again) and "Acme" not in _last(again), "only after the code"
    answer = _say(again, _code(mails))
    assert answer.startswith("Welcome back") and "Acme" in answer and "TrustGate" in answer
    assert len(turns) == asked
    _say(again, "What else?")
    assert "been here before" in turns[-1][1]["visitor"]
    clock.sleep(0.1)
    assert chat[-1] == ("What else?", "I built TrustGate.") and len(chat) == 5, "the same spreadsheet"

    assert "deleted" in _say(again, "forget me") and not kept["notes"] and not kept["chats"]
    _say(again, "And more?")
    clock.sleep(0.1)
    assert not kept["notes"], "deleted stays deleted"


@pytest.mark.ui
def test_a_remembered_job_is_known_until_another_is_named(page):
    visit, kept, mails, turns = page
    app = visit()
    _say(app, "ML engineer at Globex")
    _say(app, "PyTorch")
    assert turns[-1][1]["job"]
    _say(app, "Remember me")
    _say(app, "jane@acme.com")
    assert "ML engineer at Globex" in _say(app, _code(mails))
    again = visit()
    _say(again, "I've been here before")
    _say(again, "jane@acme.com")
    _say(again, _code(mails))
    _say(again, "Are you a fit?")
    assert turns[-1][1]["known_job"] == "ML engineer\nWhat matters most: PyTorch" and not turns[-1][1]["job"]
    _say(again, "We're hiring a data scientist")
    _say(again, "SQL")
    _say(again, "Are you a fit for it?")
    assert turns[-1][1]["known_job"] is None


@pytest.mark.ui
def test_what_is_kept_is_said_before_it_is_kept(page, cfg):
    visit, kept, mails, _ = page
    note = cfg.ui.keep_chat.remember_note
    assert "email address" in note and "whole chat" in note and "forget me" in note
    app = visit()
    assert note in _say(app, "remember me")
    _say(app, "no thanks")

    app = visit()
    _say(app, "Your skills?")
    _say(app, "email me this chat")
    _say(app, "jane@acme.com")
    _say(app, _code(mails))
    assert note in _say(app, "remember me") and not kept["chats"], "proven, but not told yet"
    assert "No problem" in _say(app, "No thanks") and not kept["chats"]
    _say(app, "remember me")
    assert kept["chats"], "asked again after reading it"

    app = visit()
    _say(app, "Your skills?")
    _say(app, "email me this chat")
    _say(app, "amy@acme.com")
    _say(app, _code(mails))
    _say(app, "remember me")
    _say(app, "ok tell me about your projects")
    assert len(kept["chats"]) == 1, "a question is not a yes"
    _say(app, "and remember me")
    assert len(kept["chats"]) == 2


@pytest.mark.ui
def test_a_row_that_failed_is_saved_with_the_next(page, monkeypatch):
    visit, kept, mails, _ = page
    app = visit()
    _say(app, "remember me")
    _say(app, "jane@acme.com")
    _say(app, _code(mails))
    works = OwnerScript.ask

    def down(*_a, **_f):
        raise OSError

    monkeypatch.setattr(OwnerScript, "ask", down)
    _say(app, "One?")
    clock.sleep(0.1)
    monkeypatch.setattr(OwnerScript, "ask", works)
    _say(app, "Two?")
    clock.sleep(0.1)
    (chat,) = kept["chats"].values()
    assert [q for q, _ in chat[1:]] == ["One?", "Two?"]


@pytest.mark.ui
def test_a_wrong_code_or_another_address_opens_nothing(page):
    visit, kept, mails, turns = page
    script = OwnerScript("u", "me@example.com")
    kept["notes"][script.note_id("jane@acme.com")] = {"company": "Acme"}
    app = visit()
    _say(app, "I've been here before")
    _say(app, "jane@acme.com")
    wrong = f"{(int(_code(mails)) + 1) % 10**6:06}"
    assert "isn't the code" in _say(app, wrong)
    _say(app, "bob@acme.com")
    assert "don't have anything" in _say(app, _code(mails))
    _say(app, "I've been here before")   # bob is proven, jane is not
    assert "Acme" not in _last(app)
    _say(app, "forget me")
    assert kept["notes"], "bob can't delete jane's note"


@pytest.mark.ui
def test_an_ordinary_question_leaves_the_exchange(page):
    visit, kept, mails, turns = page
    app = visit()
    _say(app, "I've been here before")
    assert "No problem" in _say(app, "forget it") and not kept["model"]
    _say(app, "I've been here before")
    assert _say(app, "Tell me about your projects") == "I built TrustGate." or "TrustGate" in _last(app)
    assert not mails and len(turns) == 1


@pytest.mark.ui
def test_asking_in_words_starts_the_copy_and_not_the_model(page):
    visit, _, mails, turns = page
    app = visit()
    _say(app, "Your skills?")
    assert "email address" in _say(app, "Can you email me this questions conversation we had?")
    _say(app, "jane@acme.com")
    assert "copy of this chat" in _say(app, _code(mails)) and len(turns) == 1


@pytest.mark.ui
def test_a_misheard_request_is_understood_by_its_meaning(page, monkeypatch):
    visit, kept, mails, turns = page
    app = visit()
    _say(app, "Your skills?")
    assert not kept["model"], "an ordinary question costs no extra call"
    _say(app, "How do you save your models?")
    assert len(turns) == 2 and len(kept["model"]) == 1
    assert "email address" in _say(app, "Can you email me the disco version we had?")
    assert len(kept["model"]) == 2, "asked once"
    _say(app, "jane@acme.com")
    assert "copy of this chat" in _say(app, _code(mails))
    assert len(turns) == 2 and len(kept["model"]) == 2
    assert not any("@" in message for message in kept["model"])

    def down(*_a):
        raise RuntimeError("down")

    monkeypatch.setattr(keep, "build_llm", down)
    _say(app, "Please forward the disco version")
    assert len(turns) == 3, "without the model it is a question like any other"


def test_an_updated_script_is_noticed_within_minutes(monkeypatch):
    now, can = [0.0], [["people"]]
    monkeypatch.setattr(OwnerScript, "ask", lambda *_a, **_f: {"can": can[0]})
    script = OwnerScript("u", "k", clock=lambda: now[0])
    script.check()
    assert script.can(REMEMBER) and not script.can(LOG)
    can[0], now[0] = ["people", "log"], 121.0
    script.can(LOG)
    clock.sleep(0.1)
    assert script.can(LOG)


@pytest.mark.ui
def test_no_thanks_ends_the_offer(page, cfg):
    visit, *_ = page
    app = visit()
    for question in ("Your skills?", "Your projects?", "Your papers?"):
        _say(app, question)
    _click(app, "No thanks")
    _say(app, "Your degree?")
    assert cfg.ui.keep_chat.copy_label not in _labels(app)


@pytest.mark.ui
def test_answers_and_votes_are_logged_without_contacts(page, cfg):
    visit, kept, *_ = page
    app = visit()
    assert cfg.ui.learning_log.notice in " ".join(str(m.value) for m in app.markdown)
    _say(app, "My name is Jane Doe. Your skills?")
    app.feedback[0].set_value(0).run()
    clock.sleep(0.2)
    ((entry_id, entry),) = kept["log"].items()
    assert entry["question"] == "My name is [name]. Your skills?" and entry["topic"] == "skills"
    assert entry["answer"] == "I built TrustGate." and kept["votes"] == {entry_id: "no"}


@pytest.mark.ui
def test_with_an_older_script_only_the_copy_is_offered(page, cfg, monkeypatch):
    visit, kept, mails, _ = page

    def old(self, action, **_f):
        raise RuntimeError("booking script: request")

    monkeypatch.setattr(OwnerScript, "ask", old)
    app = visit()
    for question in ("Your skills?", "Your projects?", "Your papers?"):
        _say(app, question)
    assert cfg.ui.keep_chat.copy_label in _labels(app)
    assert not {cfg.ui.keep_chat.remember_label, cfg.ui.keep_chat.returning} & _labels(app)
    assert not app.feedback
    assert "can't remember visitors" in _say(app, "Can you remember me?")
    assert "email address" in _say(app, "Email me a copy of this chat and remember me for next time")


@pytest.mark.ui
def test_code_emails_are_limited(page):
    visit, _, mails, _ = page
    app = visit()
    _say(app, "I've been here before")
    _say(app, "jane@acme.com")
    for _ in range(codes.CODES_PER_ADDRESS - 1):
        _click(app, codes.RESEND)
    assert "tomorrow" in _click(app, codes.RESEND) and len(mails) == codes.CODES_PER_ADDRESS
