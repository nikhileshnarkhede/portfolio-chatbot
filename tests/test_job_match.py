"""
The clone asks about the job, compares it with the resume, and leaves private
topics to the owner.
"""

from __future__ import annotations

import re

import pytest
from langchain_core.messages import AIMessage

from portfolio_chatbot import interview, job_match, job_posting, private_topics
from portfolio_chatbot.config import load_config
from portfolio_chatbot.graph import clear_cache, run_turn
from portfolio_chatbot.nodes.route import route

POSTING = """Machine Learning Engineer, Acme Robotics
About the role
Send your resume to jobs@acme.example and we will schedule a call.
Responsibilities
- Train and deploy PyTorch models for predictive maintenance of factory robots
- Build retrieval systems with LangChain and vector databases
Requirements
- 5+ years of experience with production machine learning
- Kubernetes in production. We are unable to sponsor visas for this role.
- Experience with time series data
"""


def picks(prompt: str) -> str:
    """What a careless model returns: every job line shown by one resume line."""
    line = re.search(r"\[(\d+)\] [^\n]*: I ", prompt)[1]
    asks = re.findall(r"^J(\d+): .*(?:PyTorch|years|Kubernetes)", prompt, re.MULTILINE)
    return "\n".join([f"J{n} | {'GAP' if i == 2 else line}" for i, n in enumerate(asks)] + ["Quantum computing | 1"])


class Recorder:
    """Keeps every prompt it is given."""

    def __init__(self):
        self.prompts: list[str] = []

    def invoke(self, prompt):
        self.prompts.append(str(prompt))
        return AIMessage(content="ok")

    def stream(self, prompt):
        self.prompts.append(str(prompt))
        text = str(prompt)
        yield AIMessage(content=picks(text) if "numbered lines from a resume" in text
                        else "1" if "Pick the numbered resume lines" in text else "A good match.")


@pytest.fixture
def model(monkeypatch):
    recorder = Recorder()
    for module in ("generate", "summarize"):
        monkeypatch.setattr(f"portfolio_chatbot.nodes.{module}.build_llm",
                            lambda c, model=None: recorder)
    clear_cache()
    yield recorder
    clear_cache()


# ---------------------------------------------------------------- recognising a job

def test_a_pasted_posting_is_recognised_and_a_long_question_is_not():
    assert job_posting.is_posting(POSTING)
    assert not job_posting.is_posting("Could you tell me about your experience with PyTorch? " * 8)


@pytest.mark.parametrize("text, expected", [
    ("We're hiring for a Senior ML Engineer.", "Senior ML Engineer"),
    ("I am recruiting for an AI engineer at Acme", "AI engineer at Acme"),
    ("we have an opening for a data scientist", "data scientist"),
    ("I'm hiring", ""),
    ("I'm looking for your paper on calibration", None),
    ("Are you looking for a data scientist role?", None),
    ("What did you do as a research engineer?", None),
])
def test_hiring_messages(text, expected):
    assert job_posting.hiring_for(text) == expected


@pytest.mark.parametrize("text, title", [
    ("Machine Learning Engineer", True), ("Senior data scientist, fintech", True),
    ("Tell me about your engineer years", False), ("Which engineer roles?", False), ("hello", False),
])
def test_titles(text, title):
    assert job_posting.is_title(text) is title


def test_requirements_are_searched_before_the_company_blurb():
    needs = job_posting.needs("We love dogs and free snacks here.\n- Experience with PyTorch models")
    assert needs[0] == "Experience with PyTorch models"


# ---------------------------------------------------------------- private topics

@pytest.mark.parametrize("question", [
    "Do you need visa sponsorship?", "Will you require sponsorship in the future?", "Are you on H-1B?",
    "Do you have a green card?", "Are you authorized to work in the US?", "Are you a US citizen?",
    "Are you on STEM OPT?", "Will you need any paperwork to keep you here long term?", "what's your immigration status",
])
def test_private_questions_never_reach_the_model(question, cfg, fake_index, model):
    final = run_turn(cfg, question, thread_id=question)
    assert final["answer"] == cfg.safety.private_topics[0].reply
    assert not model.prompts


@pytest.mark.parametrize("question", [
    "Which projects have you built with LLMs?", "Is that advisable?", "Did you revisit the design?",
    "What are you looking for next?",
])
def test_ordinary_questions_are_not_private(question, cfg):
    assert private_topics.find(question, cfg) is None


def test_the_private_sentence_is_cut_from_a_job_and_the_rest_stays(cfg):
    text, topic = private_topics.remove(POSTING, cfg)
    assert topic and "sponsor" not in text
    assert "Kubernetes in production." in text and text.count("\n") == POSTING.strip().count("\n")


# ---------------------------------------------------------------- the match

def test_a_match_compares_the_job_and_says_what_was_left_out(cfg, fake_index, model):
    final = run_turn(cfg, job_posting.label(POSTING), thread_id="m1", job=POSTING)
    assert final["route"]["rule_name"] == "job_match"
    assert {d.metadata["chunk_type"] for d in final["documents"]} <= set(cfg.retrieval.job_match.types)
    assert "Kubernetes" in model.prompts[0] and "unable to sponsor" not in model.prompts[0]
    assert "**Train and deploy PyTorch models for predictive maintenance of factory robots.**" in final["answer"] and "Quantum" not in final["answer"]
    assert "5+ years" in final["answer"].split("doesn't show")[1]
    assert final["answer"].endswith(cfg.safety.private_topics[0].in_job)


def _lines(cfg, *docs):
    from langchain_core.documents import Document
    return job_match.evidence([Document(page_content=text, metadata=meta) for text, meta in docs], cfg)


def test_the_match_is_built_from_resume_lines_only(cfg):
    lines = _lines(cfg, ("### Tutor\nNikhilesh works as a tutor at a school, and wrote his own lessons.\n"
                         "**Code:** https://example.com", {"role": "Tutor", "company": "School", "chunk_type": "experience"}),
                   ("### Tools\nDocker, Python, SQL Server, Rust.", {"name": "Tools", "chunk_type": "skills"}))
    assert len(lines) == 2 and lines[0].text.startswith("I work as a tutor") and "his" not in lines[0].text
    job = "Teacher\n- Teach\n- Python and Docker\n- 5 years of teaching\n- Kubernetes"
    text = job_match.render("J1 | 1\nJ2 | [2]\nJ3 | 1\nJ4 | 2\nJ4 | 1\nJuggling with fire | 1\nJ9 | 1",
                            lines, job, only_title=False)
    assert "*Tutor, School*: I work as a tutor" in text
    assert "I list Docker, Python" in text and "Rust" not in text
    missing = text.split("doesn't show")[1]
    assert "5 years of teaching" in missing and "Kubernetes" in missing
    assert "Juggling" not in text and "partial match" in text and "Of the 4" in text


@pytest.mark.parametrize("row", ["J1 | GAP", "J1 | GAP |", "J1 |", "| J1 | GAP |", "GAP | J1 |", "FIT | J1 | GAP", "- J1 | none"])
def test_a_gap_is_never_dropped_however_it_is_written(row):
    text = job_match.render(row + "  ", [], "Engineer\n- 5+ years of Rust", only_title=False)
    assert "- 5+ years of Rust" in text


def test_job_lines_come_from_the_job_itself():
    job = "AI Engineer\nAbout us\n- Build RAG tools; ship them.\nWhat matters most: Python, SQL and evaluation"
    assert job_match.job_lines(job) == ["About us", "Build RAG tools; ship them", "Python", "SQL", "evaluation"]


def test_tools_stay_with_their_project_and_nothing_picked_is_lost(cfg):
    lines = _lines(cfg, ("### P\nBuilt a model that predicts failures. " + "More words here. " * 20 +
                         "\n**Tools & skills:** PyTorch, MLflow.", {"name": "P", "chunk_type": "project"}),
                   ("### AI\nLLMs, RAG.", {"name": "AI", "chunk_type": "skills"}))
    job = "Engineer\n- Train PyTorch models\n- Train and evaluate models\n- LLM\n- iOS apps"
    text = job_match.render("J1 | 1\nJ2 | 1\nJ3 | 2\nJ4 | GAP", lines, job, only_title=False)
    assert "(Tools: PyTorch, MLflow)" in job_match.numbered(lines)
    assert "Skills listed there: PyTorch." in text and "MLflow" not in text
    assert "**Train and evaluate models.**" in text and "I list LLMs" in text
    assert "- iOS apps" in text and "More words here. Skills listed" in text


def test_the_current_job_comes_first_and_the_one_before_it_second(cfg, fake_index, model):
    final = run_turn(cfg, "What is your current role, and what came before it?", thread_id="m8")
    periods = [d.metadata["period"] for d in final["documents"]]
    assert periods[0].endswith("Present") and periods[1] == "Jun 2025 – Dec 2025"
    assert periods[-1] == "May 2020 – May 2021" and not final["context_truncated"]


def test_overlooked_proof_and_names_are_put_right(cfg):
    lines = _lines(cfg, ("### Pump\nBuilt a model that predicts pump failures from sensor data.\n"
                         "**Skills:** PyTorch, Time Series.", {"name": "Pump model", "chunk_type": "project"}),
                   ("### Kit\nPyTorch, Docker.", {"name": "Kit", "chunk_type": "skills"}),
                   ("### AI\nVector Databases, RAG.", {"name": "AI", "chunk_type": "skills"}))
    job = "Engineer\n- Train PyTorch models that predict failures\n- Deploy with Docker and CI/CD on Azure\n- Vector databases"
    text = job_match.render("J1 | 2\nJ2 | 2\nJ3 | 2\nJ3 | 3", lines, job, only_title=False,
                            resume="PyTorch, Docker, CI/CD, Vector Databases")
    assert "*Pump model*: Built a model" in text and "I list Vector Databases" in text
    assert text.count("**Vector databases.**") == 1 and "Of the 3" in text
    assert "Not in my resume: Azure." in text and "partial match" in text


def test_a_tools_list_found_before_its_project_still_joins_it(cfg):
    lines = _lines(cfg, ("**Skills:** PyTorch.", {"name": "Pump", "chunk_type": "project"}),
                   ("Built a model that predicts pump failures.", {"name": "Pump", "chunk_type": "project"}))
    assert len(lines) == 1 and lines[0].items == ("PyTorch",)


def test_a_question_is_answered_with_the_picked_lines(cfg):
    lines = _lines(cfg, ("Nikhilesh taught classes at a school.",
                         {"role": "Tutor", "company": "School", "period": "2024", "chunk_type": "experience"}),
                   ("Python, SQL.", {"name": "Kit", "chunk_type": "skills"}))
    assert job_match.quoted("1\n[2]\n1\n9", lines) == (
        "Here is what my resume says.\n\n- **Tutor, School** (2024): I taught classes at a school.\n- **Kit**: Python, SQL.")
    assert "doesn't cover" in job_match.quoted("NONE", lines)
    assert job_match.quoted("I have 1 job", lines) is None and job_match.quoted("99", lines) is None


def test_a_confidential_job_proves_nothing_else(cfg):
    lines = _lines(cfg, ("Nikhilesh works on pumps. Details are confidential, so he can't say more.",
                         {"role": "Engineer", "company": "Co", "chunk_type": "experience"}))
    text = job_match.render("J1 | 1", lines, "Dev\n- Monitor model performance", only_title=False)
    assert "- Monitor model performance" in text.split("doesn't show")[1]


def test_a_gap_that_is_half_there_says_which_half(cfg):
    lines = _lines(cfg, ("Docker, CI/CD.", {"name": "Kit", "chunk_type": "skills"}))
    text = job_match.render("J1 | GAP\nJ2 | GAP", lines, "Dev\n- Deploy with Docker and CI/CD on Azure\n- Ship with Kubernetes",
                            only_title=False, resume="Docker, CI/CD")
    assert "I list Docker, CI/CD. Not in my resume: Azure." in text and "- Ship with Kubernetes" in text


def test_a_retired_model_is_skipped(cfg):
    from portfolio_chatbot.llm.fallback import run_with_fallback

    def call(model):
        if model == cfg.llm.model_chain[1]:
            raise RuntimeError("Error code: 429 - rate_limit_exceeded")
        if model == cfg.llm.model_chain[2]:
            raise RuntimeError("Error code: 404 - {'error': {'code': 'model_not_found'}}")
        return "ok"

    assert run_with_fallback(cfg, call, start_index=1).model_used == cfg.llm.model_chain[3]


def test_a_job_with_nothing_in_common_is_called_that(cfg):
    text = job_match.render("J1 | GAP\nJ2 | GAP", [], "iOS\nSwift\nSwiftUI", only_title=False)
    assert text.startswith("Honestly") and "What I can point to" not in text


def test_unreadable_picks_do_not_reach_the_page(cfg):
    assert job_match.render("I am a great match!", [], "iOS\nSwift", only_title=False) is None


def test_a_title_alone_claims_no_gaps(cfg):
    lines = _lines(cfg, ("Built and tested a model that predicts failures.", {"name": "P", "chunk_type": "project"}))
    text = job_match.render("Train models | 1\nCloud | GAP", lines, "ML Engineer", only_title=True)
    assert "Paste the job description" in text and "Cloud" not in text


def test_later_answers_still_know_the_job(cfg, fake_index, model):
    run_turn(cfg, job_posting.label(POSTING), thread_id="m2", job=POSTING)
    final = run_turn(cfg, "What did you do at Bajaj?", thread_id="m2")
    assert "[The job this recruiter is hiring for]" in model.prompts[-1]
    assert "unable to sponsor" not in model.prompts[-1]
    assert final["route"]["rule_name"] != "job_match"
    assert not final["matching"]


@pytest.mark.parametrize("question", [
    "What is the hardest technical problem you have solved?", "Tell me about a time something went wrong.",
    "When did you disagree with someone?", "Which project are you proudest of?",
    "Why did you move from mechanical engineering to machine learning?",
    "What job titles are you looking for?", "What are you looking for next?",
    "When can you start, and would you relocate?", "What are your salary expectations?",
])
def test_interview_questions_reach_the_interview_answers(question, runnable_config):
    assert route({"question": question}, runnable_config)["route"]["rule_name"] == "interview"


@pytest.mark.parametrize("question", [
    "How did you predict equipment failure at Bajaj?", "How does your mechanical engineering background help you in ML?",
])
def test_other_questions_do_not(question, runnable_config):
    assert route({"question": question}, runnable_config)["route"]["rule_name"] != "interview"


def test_every_interview_answer_is_given_word_for_word(cfg, fake_index, model):
    raw = cfg.resume_path.read_text(encoding="utf-8")
    rules = [r for r in cfg.retrieval.routing.routes if r.answer]
    assert rules and {r.answer for r in rules} == set(re.findall(r'<answer name="([^"]+)"', raw))
    for rule in rules:
        text = interview.answer(rule.answer, cfg)
        assert text and "own words" not in text and "#" not in text
        assert text.splitlines()[0] in raw
    final = run_turn(cfg, "Which project are you proudest of?", thread_id="i1")
    assert final["answer"].startswith("TrustGate. I wanted to know") and not model.prompts


def test_without_a_written_answer_the_model_answers(cfg, fake_index, model, monkeypatch):
    monkeypatch.setattr(interview, "answer", lambda name, cfg: None)
    run_turn(cfg, "Which project are you proudest of?", thread_id="i2")
    assert model.prompts


def test_an_empty_or_unreadable_match_goes_to_the_next_model(cfg, fake_index, monkeypatch):
    first, second = cfg.llm.careful_models
    replies = {first: "", second: "A great match!"}
    efforts = []

    class Model:
        def __init__(self, name):
            self.name = name

        def stream(self, prompt):
            yield AIMessage(content=replies.get(self.name, picks(str(prompt))))

    def build(c, model=None):
        efforts.append(c.llm.reasoning_effort)
        return Model(model)

    monkeypatch.setattr("portfolio_chatbot.nodes.generate.build_llm", build)
    clear_cache()
    final = run_turn(cfg, job_posting.label(POSTING), thread_id="m9", job=POSTING)
    clear_cache()
    assert "**What I can point to**" in final["answer"] and final["error"] is None
    assert final["model_used"] == "openai/gpt-oss-20b" and len(final["model_attempts"]) == 3
    assert set(efforts) == {"low"}


def test_a_later_question_about_the_job_gets_the_same_evidence(cfg, fake_index, model):
    first = run_turn(cfg, job_posting.label(POSTING), thread_id="m3", job=POSTING)
    later = run_turn(cfg, "Which of your projects is closest to this job?", thread_id="m3")
    assert later["route"]["rule_name"] == "job"
    assert later["documents"] == first["documents"]


def test_a_bare_title_still_gets_a_full_set_of_evidence(cfg, fake_index, model):
    final = run_turn(cfg, "Job: ML engineer", thread_id="m4", job="ML engineer")
    assert len(final["documents"]) >= 10


def test_a_match_starts_with_the_larger_model_and_leaves_the_usual_one_alone(cfg, fake_index, model):
    final = run_turn(cfg, "Job: ML engineer", thread_id="m5", job="ML engineer")
    assert final["model_used"] == cfg.llm.careful_models[0]
    assert run_turn(cfg, "Hello there", thread_id="m5")["model_used"] == cfg.llm.primary_model


def test_questions_about_jobs_get_the_strict_prompt(cfg, fake_index, model):
    final = run_turn(cfg, "What did you do in your internships?", thread_id="m6")
    assert final["model_used"] == cfg.llm.careful_models[0]
    assert "The lines are shown to the recruiter word for word" in model.prompts[-1]


@pytest.mark.parametrize("question", [
    "What did you do at Bajaj?", "What tools did you use at Artenal?", "Tell me about your time at DRDO.",
    "What did you build at Tech-Neo?", "What did you do at ARDE?",
])
def test_questions_naming_a_past_employer_quote_the_resume(question, runnable_config, cfg):
    name = route({"question": question}, runnable_config)["route"]["rule_name"]
    assert name == "experience" and name in cfg.llm.careful_routes


def test_harder_questions_are_not_mistaken_for_arde(runnable_config):
    asked = "What was harder, the garden robot or the model?"
    assert route({"question": asked}, runnable_config)["route"]["rule_name"] != "experience"


def test_a_confidential_job_is_described_in_the_owners_words(cfg, fake_index, model):
    final = run_turn(cfg, "What do you do at Choir Corp?", thread_id="m7")
    assert "confidential" in final["answer"] and not model.prompts


def test_a_fork_does_not_inherit_the_private_topics():
    assert load_config("my_profile").safety.private_topics == []


# ---------------------------------------------------------------- on the page

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from portfolio_chatbot.config import PROJECT_ROOT  # noqa: E402


@pytest.fixture
def app(cfg, fake_index, model, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    return AppTest.from_file(str(PROJECT_ROOT / "ui" / "app.py"), default_timeout=120).run()


def _said(app) -> list[str]:
    return [m["content"] for m in app.session_state.transcript]


@pytest.mark.ui
def test_the_clone_asks_for_the_position_then_what_matters(app, cfg, model):
    texts = cfg.ui.job_match
    app.button[0].click().run()
    assert _said(app) == [texts.offer, texts.ask_position]
    assert [b.label for b in app.button] == [texts.just_looking]

    app.chat_input[0].set_value("Machine Learning Engineer").run()
    assert _said(app)[-1] == texts.ask_priority and not model.prompts

    app.chat_input[0].set_value("RAG systems and evaluation").run()
    assert not app.exception
    assert "Title: Machine Learning Engineer\nJ1: RAG systems\nJ2: evaluation" in model.prompts[0]
    assert app.button[0].label == "What is the hardest technical problem you have solved?"


@pytest.mark.ui
def test_a_pasted_posting_is_matched_at_once_though_it_mentions_a_resume(app, model):
    app.chat_input[0].set_value(POSTING).run()
    assert not app.exception
    assert len(model.prompts) == 1 and "Kubernetes" in model.prompts[0]
    assert len(app.session_state.transcript) == 2


@pytest.mark.ui
def test_nobody_has_to_answer(app, cfg, model):
    app.button[0].click().run()
    app.button[0].click().run()   # Just looking
    assert _said(app)[-1] == cfg.ui.job_match.just_looking_reply and not model.prompts

    app.chat_input[0].set_value("We're hiring").run()
    app.chat_input[0].set_value("What are your strongest technical skills?").run()
    assert len(model.prompts) == 1 and not app.session_state.job_stage
    assert _said(app)[-1] == "A good match."
