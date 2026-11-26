"""The evaluation driver must surface failures and return a failing status."""

from types import SimpleNamespace

from evaluation import __main__ as driver


def test_failed_check_reports_stderr(monkeypatch, tmp_path):
    monkeypatch.setattr(driver, "RESULTS", tmp_path)
    monkeypatch.setattr(driver.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stdout="starting...\n", stderr="Traceback\nFileNotFoundError: graph.json\n"))
    check = SimpleNamespace(name="broken", module="unused", args=(), interp="heterograph")
    code, tail = driver._run_one(check, [])
    assert code == 1
    assert tail == "FileNotFoundError: graph.json"
    assert "Traceback" in (tmp_path / "broken.log").read_text()


def test_unexpected_exit_code_fails_battery(monkeypatch, capsys):
    check = SimpleNamespace(name="broken", interp="heterograph")
    monkeypatch.setattr(driver.sys, "argv", ["evaluation"])
    monkeypatch.setattr(driver, "CHECKS", [check])
    monkeypatch.setattr(driver, "_run_one", lambda *a: (137, "killed"))
    assert driver.main() == 1
    assert "1 failed" in capsys.readouterr().out
