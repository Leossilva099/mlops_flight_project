"""Unit tests for the alarm -> GitHub issue notifier. No real API calls."""
import io
import json
import urllib.error

import pytest

from monitoring import notify

PERFORMANCE = {"fl_date": "2024-02-16", "alarm": "performance", "subject": "2024-02-16",
         "detail": "macro-F1 0.230 below always-on_time's 0.307", "could_fire_at": "2026-12-06T04:02:31+00:00"}
DRIFT = {"fl_date": "2024-02-20", "alarm": "input drift", "subject": "2024-02-20",
        "detail": "PSI > 0.25: {'dest': 0.315}", "could_fire_at": None}


def test_titles_identify_the_alarm():
    assert notify.issue_title(PERFORMANCE) == "[monitoring] performance: 2024-02-16"
    assert notify.issue_title(DRIFT) == "[monitoring] input drift: 2024-02-20"


def test_plan_skips_alarms_that_already_have_an_issue():
    new = notify.plan_issues([PERFORMANCE, DRIFT], existing_titles=["[monitoring] performance: 2024-02-16"])
    assert new == [DRIFT]


def test_plan_has_one_issue_per_title_and_no_limit():
    alarms = [dict(DRIFT, subject=f"A{i}") for i in range(15)] + [DRIFT, DRIFT]
    new = notify.plan_issues(alarms, [])
    assert len(new) == 16 and len({notify.issue_title(a) for a in new}) == 16


def test_body_mentions_detail_time_and_run():
    body = notify.issue_body(PERFORMANCE, "https://github.com/o/r/actions/runs/1")
    assert "macro-F1 0.230" in body and "2026-12-06T04:02:31" in body and "actions/runs/1" in body
    assert "Detectable since" not in notify.issue_body(DRIFT)


def test_existing_label_is_not_an_error(monkeypatch):
    github = notify.GitHub("o/r", "token")

    def already_exists(*_):
        raise urllib.error.HTTPError("url", 422, "exists", {}, io.BytesIO(b""))

    monkeypatch.setattr(github, "call", already_exists)
    github.ensure_label()  # does not raise


def test_monitoring_titles_follow_pages(monkeypatch):
    github = notify.GitHub("o/r", "token")
    pages = {1: [{"title": f"t{i}"} for i in range(100)], 2: [{"title": "last"}]}
    monkeypatch.setattr(github, "call", lambda method, path, body=None: pages[int(path.rsplit("page=", 1)[1])])
    titles = github.monitoring_titles()
    assert len(titles) == 101 and titles[-1] == "last"


def test_main_opens_only_new_issues(monkeypatch, tmp_path, capsys):
    path = tmp_path / "alarms.json"
    path.write_text(json.dumps([PERFORMANCE, DRIFT]))
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    created = []
    monkeypatch.setattr(notify.GitHub, "ensure_label", lambda self: None)
    monkeypatch.setattr(notify.GitHub, "monitoring_titles", lambda self: ["[monitoring] performance: 2024-02-16"])
    monkeypatch.setattr(notify.GitHub, "create_issue",
                        lambda self, title, body: created.append(title) or {"number": 7})
    notify.main([str(path)])
    assert created == ["[monitoring] input drift: 2024-02-20"]
    assert "2 alarms, 1 new issues" in capsys.readouterr().out


def test_dry_run_creates_nothing(monkeypatch, tmp_path, capsys):
    path = tmp_path / "alarms.json"
    path.write_text(json.dumps([PERFORMANCE]))
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    notify.main([str(path), "--dry-run"])
    assert "would open: [monitoring] performance: 2024-02-16" in capsys.readouterr().out
