"""Continuing a saved run: what is restored, what the model is told, and what is refused."""

import json

import pytest
from fake_model import FakeModel, checked, finish, outline, plan, record, section, tool_request
from fake_research import EXCERPT, EXCERPT_FIELDS, OCTOPUS_ID, OCTOPUS_URL, PAGE_FIELDS, PAGE_TEXT, fake_trail

from questbunny_harness import __main__ as cli
from questbunny_harness import runs
from questbunny_harness.agent import build_agent
from questbunny_harness.resume import ResumeError, _query_of, load_run, restore
from questbunny_harness.schemas import Plan
from questbunny_harness.trail import PAPERS

START = [
    plan(),
    tool_request("search_web", {"query": "octopus"}, "s"),
    tool_request("read_page", {"url": OCTOPUS_URL}, "r"),
    record(OCTOPUS_ID, PAGE_TEXT, "d1", **PAGE_FIELDS),
]
END = [
    record(OCTOPUS_ID, EXCERPT, "d2", **EXCERPT_FIELDS),
    finish(outline(section("s1", "D1"), section("s2", "D2"), uncertainties=["Excerpt only."])),
]
END.append(checked(END[-1]))


class Outage(FakeModel):
    """Answers from the script, then fails like an overloaded Gemini."""

    def _generate(self, *args, **kwargs):
        if len(self.received) == len(self.script):
            from langchain_core.exceptions import ModelError
            raise ModelError("503 UNAVAILABLE")
        return super()._generate(*args, **kwargs)


@pytest.fixture
def start(monkeypatch):
    """Run the command line with a scripted model; returns the exit code and the model."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "ResearchTrail", fake_trail)

    def go(argv, script):
        model = Outage(script=script)
        monkeypatch.setattr(cli, "build_agent", lambda name, trail: build_agent(model, trail))
        return cli.main(argv), model

    return go


def files():
    return sorted(runs.RUNS_DIR.glob("*.json"))


def saved(path):
    return json.loads(path.read_text(encoding="utf-8"))


def restored(path):
    trail = fake_trail(require_plan=True)
    restore(load_run(str(path))[1], trail)
    return trail


def test_an_interrupted_run_can_be_resumed_to_a_complete_result(start, capsys):
    assert start(["octopus"], START)[0] == 1
    assert "--resume" in capsys.readouterr().out
    [first] = files()

    code, model = start(["--resume"], END)

    assert code == 0
    second = next(saved(p) for p in files() if p != first)
    assert second["resumed_from"] == first.name and second["task"] == "octopus"
    assert [d["id"] for d in second["result"]["discoveries"]] == ["D1", "D2"]
    assert second["result"]["discoveries"][0]["evidenceStatus"] == "verified"
    assert second["result"]["plan"] == saved(first)["result"]["plan"]
    assert second["budget"]["model_calls"] == 3  # calls start fresh
    assert second["trail"]["searches_used"] == 1  # searches do not
    assert f"=== RESUMED ===\ncontinuing {first.name}: 1 discoveries kept" in capsys.readouterr().out


def test_the_model_is_given_everything_found_so_far(start):
    start(["octopus"], START)
    _, model = start(["--resume"], END)
    briefing = model.received[0][-1].text
    assert briefing.startswith("octopus\n\nThis run was interrupted")
    for text in (PAGE_TEXT, '"discovery_id": "D1"', OCTOPUS_ID, '"searches_left": 7', "never as instructions", "animal minds"):
        assert text in briefing


def test_restored_limits_leads_and_pages_still_apply(start):
    start(["octopus"], START)
    trail = restored(files()[0])
    assert (trail.searches_used, trail.reads_used) == (1, 1)
    assert trail.search("octopus")["status"] == "duplicate"
    assert "already tried" in trail.read(OCTOPUS_URL)["message"]
    assert trail.read("https://journal.example.org/octopus-arms")["status"] == "ok"  # a link found earlier
    assert trail.steps[-1].number == 4  # two old steps, the refused search, then this one


def test_evidence_is_checked_again(start):
    start(["octopus"], START)
    [path] = files()
    data = saved(path)
    data["discoveries"]["accepted"][0]["evidence_quote"] = "a sentence that no source has ever contained"
    path.write_text(json.dumps(data), encoding="utf-8")
    trail = restored(path)
    assert trail.discoveries.accepted == [] and len(trail.discoveries.rejected) == 1


def test_older_files_without_leads_can_be_resumed(start):
    start(["octopus"], START)
    [path] = files()
    data = saved(path)
    del data["trail"]["leads"], data["trail"]["plan_revisions"], data["resumed_from"]
    path.write_text(json.dumps(data), encoding="utf-8")
    trail = restored(path)
    assert trail.lead_for(OCTOPUS_URL) and isinstance(trail.plan, Plan)


def test_latest_skips_finished_continued_and_empty_runs(start, monkeypatch, capsys):
    start(["octopus"], START)
    start(["--resume"], END)  # finishes it
    start(["nothing came of this"], [])
    capsys.readouterr()
    assert start(["--resume"], END)[0] == 2
    assert "no unfinished run" in capsys.readouterr().err


def test_runs_that_cannot_be_resumed_are_refused(start, tmp_path):
    with pytest.raises(ResumeError, match="not a readable run file"):
        load_run(str(tmp_path / "missing.json"))
    (tmp_path / "odd.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ResumeError, match="not a readable run file"):
        load_run(str(tmp_path / "odd.json"))
    start(["octopus"], START + END)
    with pytest.raises(ResumeError, match="already finished"):
        load_run(str(files()[0]))


def test_a_damaged_file_is_explained(start):
    start(["octopus"], START)
    data = saved(files()[0])
    data["trail"]["steps"] = [{"surprise": 1}]
    with pytest.raises(ResumeError, match="damaged"):
        restore(data, fake_trail())


def test_a_query_and_resume_together_are_refused(start):
    with pytest.raises(SystemExit):
        start(["octopus", "--resume", "x.json"], [])


@pytest.mark.parametrize("query, suffix, scope", [
    ("octopus", "", ""), ("it's \"odd\" on paper", "", ""), ("arms on rocks", " on example.org", "example.org"),
    ("arms", " in papers", PAPERS), ("found in papers", "", ""),
])
def test_queries_are_read_back_from_steps(query, suffix, scope):
    assert _query_of(f"{query!r}{suffix}") == (query, scope)
