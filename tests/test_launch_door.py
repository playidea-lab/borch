"""The front door has to work for a stranger: the link to try it comes first, and there is
somewhere to say what happened.

Written before the first public post (2026-12-08). The experiment that follows it judges
the project by outside feedback, so the two things a newcomer needs before anything else
are held here: the README's first screen reaches the running site before any table, and
the issue forms ask what a report is useless without — the browser and the adapter.
"""
import pathlib
import re

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
SITE = "https://playidea-lab.github.io/borch/site/"
FORMS = ROOT / ".github" / "ISSUE_TEMPLATE"


def test_the_readme_reaches_the_site_before_any_table():
    """A reader scrolling past a benchmark table to find the link has already been lost."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    # The landing page itself — `…/site/compare.html` starts with the same prefix and is a
    # table of numbers, not a place to try anything.
    found = re.search(re.escape(SITE) + r"(?=[\s)>\]]|$)", text)
    table = re.search(r"^\|", text, re.M)
    assert found, "the README does not link the site"
    link = found.start()
    assert table is None or link < table.start(), (
        "the site link comes after the first table — put the way to try it on the first screen")


def _form(name):
    path = FORMS / name
    assert path.exists(), f"{path.relative_to(ROOT)} is missing"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _ids(form):
    return {item.get("id") for item in form["body"] if item.get("id")}


def test_a_teaching_report_asks_whether_it_worked_in_class():
    """The experiment's main question, asked of the people it is about."""
    form = _form("teaching.yml")
    assert form["name"] and form["description"]
    assert {"course", "worked", "blocker"} <= _ids(form)


def test_a_bug_report_asks_for_the_browser_and_the_adapter():
    """A WebGPU report without the adapter cannot be reproduced — every number here carries one."""
    form = _form("bug.yml")
    assert form["name"] and form["description"]
    assert {"what", "browser", "adapter", "steps"} <= _ids(form)


def test_the_chooser_points_to_the_book_before_a_blank_issue():
    config = yaml.safe_load((FORMS / "config.yml").read_text(encoding="utf-8"))
    assert config["blank_issues_enabled"] is True
    assert any("BOOK.md" in link["url"] for link in config["contact_links"])
