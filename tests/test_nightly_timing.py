"""The nightly log says which row took the night.

Written 2026-12-08: of fifty logs, a dozen runs took three to sixteen hours where the
usual is twenty-eight minutes, and two of the longest passed every row — the log held no
clock, so which row sat there could not be told. Every row now carries the time it
started and how long it ran, and the end of the log names the slowest rows.
"""
import importlib.util
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("nightly", HERE / "browser" / "nightly.py")
nightly = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nightly)


def _py(code):
    return [sys.executable, "-c", code]


def _run(tmp_path, checks):
    """A real file, as the nightly's own: the children write into its descriptor."""
    path = tmp_path / "night.log"
    with path.open("w", encoding="utf-8") as log:
        failed, timings = nightly.run_rows(checks, HERE, log)
    return failed, timings, path.read_text(encoding="utf-8")


def test_each_row_carries_its_start_time_and_its_duration(tmp_path):
    checks = [("quick", _py("pass")), ("slow", _py("import time; time.sleep(1.2)"))]
    failed, timings, text = _run(tmp_path, checks)
    assert failed == []
    # The command line says when it began, so a stall reads against the wall clock.
    assert len(re.findall(r"^\$ \[\d\d:\d\d:\d\d\] ", text, re.M)) == 2
    # The verdict keeps its `== label: ok` start, and says how long the row took.
    assert re.search(r"^== quick: ok · 0m 0\ds$", text, re.M), text
    assert re.search(r"^== slow: ok · 0m 0[12]s$", text, re.M), text
    assert dict(timings)["slow"] >= 1.2


def test_a_failed_row_is_timed_too(tmp_path):
    failed, _, text = _run(tmp_path, [("broken", _py("raise SystemExit(3)"))])
    assert failed == ["broken"]
    assert re.search(r"^== broken: FAILED \(3\) · 0m \d+s$", text, re.M)


def test_the_slowest_rows_are_named_longest_first():
    timings = [("a", 30.0), ("b", 7200.0), ("c", 65.0), ("d", 1.0)]
    line = nightly.slowest(timings, 3)
    assert line == "slowest: b 120m 00s · c 1m 05s · a 0m 30s"
