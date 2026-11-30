"""Tests for a user's own benchmark cases: `--manifest` and the ignored `my_cases/` folder.

A user's files can be private. So the main promises are that a run uses ONLY the cases in the
chosen file, never quietly falls back to another one, and that Git ignores `my_cases/`.

JS analogy: tests for a CLI's `--config` flag, plus one for a `.gitignore` rule.
"""

# F811: pytest passes the imported fixtures in by argument name, which the linter reads as
# defining the name twice.
# ruff: noqa: F811

import base64
import importlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest
import respx
from fastapi.testclient import TestClient
from test_benchmark import (  # noqa: F401
    bench,
    count_requests,
    picture_bytes,
    run,
    saved,
    scripts,
    write_cases,
)
from test_pdf_analysis import SENTENCE, build, text
from test_pipeline import fake  # noqa: F401

PROJECT = Path(__file__).resolve().parents[1]
OWN = "my_cases/cases.toml"
BUILT_IN = ("builtin", "image", "fixtures/builtin.png", picture_bytes())
MINE = build(*[text(*[SENTENCE] * 12)] * 3)


def write_own(root: Path, content: str | None = None) -> None:
    """The user's folder: one PDF, and a case file naming it unless `content` is given."""
    folder = root / "my_cases"
    folder.mkdir(exist_ok=True)
    (folder / "contract.pdf").write_bytes(MINE)
    if content is None:
        content = (
            '[[case]]\nid = "contract"\nkind = "pdf"\npath = "my_cases/contract.pdf"\n'
            'question = "What is the fee?"\nexpected = "100"\n'
        )
    (folder / "cases.toml").write_text(content, encoding="utf-8")


def sent_files(fake: respx.MockRouter) -> set[str]:
    """Which of the two attachments appear in anything that was sent for counting."""
    everything = "".join(count_requests(fake))
    files = {"built-in": BUILT_IN[3], "own": MINE}
    return {
        name
        for name, data in files.items()
        if data is not None and base64.b64encode(data).decode()[:400] in everything
    }


# --- which cases are used -------------------------------------------------------------------


def test_a_chosen_case_file_is_the_only_one_used(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_cases(tmp_path, BUILT_IN)
    write_own(tmp_path)

    assert run(bench, client, "--manifest", OWN) == 0

    assert {r["case"] for r in saved(tmp_path)["results"]} == {"contract"}
    assert sent_files(fake) == {"own"}
    assert not fake["messages"].calls


def test_without_the_option_own_cases_are_left_alone(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_cases(tmp_path, BUILT_IN)
    write_own(tmp_path)

    assert run(bench, client) == 0

    assert {r["case"] for r in saved(tmp_path)["results"]} == {"builtin"}
    assert sent_files(fake) == {"built-in"}


def test_case_ids_are_chosen_from_the_chosen_file(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_cases(tmp_path, BUILT_IN)
    write_own(tmp_path)

    assert run(bench, client, "--manifest", OWN, "--cases", "builtin") == 1

    assert "unknown case: builtin. Known: contract" in capsys.readouterr().err
    assert not fake.calls


def test_full_mode_plans_only_the_chosen_cases_and_still_asks(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cases(tmp_path, BUILT_IN, ("second", "image", "fixtures/two.png", picture_bytes()))
    write_own(tmp_path)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")

    assert run(bench, client, "--mode", "full", "--manifest", OWN) == 1

    output = capsys.readouterr().out
    # One file case: 3 answers, and 2 judge calls.
    assert "at most 5 (3 answers" in output and "+ 2 judge calls" in output
    assert "Not confirmed. Nothing was sent." in output
    assert not fake.calls


def test_the_report_builds_from_own_cases(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_own(tmp_path)  # no fixtures folder at all: own cases need nothing from it
    assert run(bench, client, "--manifest", OWN) == 0
    build_report = importlib.import_module("build_report")

    assert build_report.main([]) == 0

    [page] = (tmp_path / "reports").glob("benchmark-*.html")
    assert "contract" in page.read_text(encoding="utf-8")


# --- refusing to start ----------------------------------------------------------------------


def test_a_missing_case_file_does_not_fall_back_to_the_built_in_one(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_cases(tmp_path, BUILT_IN)

    assert run(bench, client, "--manifest", "my_cases/typo.toml") == 1

    error = capsys.readouterr().err
    assert "Cannot start" in error and "my_cases/typo.toml" in error
    assert not fake.calls


@pytest.mark.parametrize(
    "content",
    [
        "",
        "# nothing yet\n",
        '[[cases]]\nid = "contract"\nkind = "pdf"\npath = "my_cases/contract.pdf"\n'
        'question = "What?"\n',
    ],
    ids=["empty", "only a comment", "misspelled heading"],
)
def test_a_case_file_with_no_cases_is_not_a_successful_run(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    content: str,
) -> None:
    write_own(tmp_path, content)

    assert run(bench, client, "--manifest", OWN) == 1

    assert f"no [[case]] entries in {OWN}" in capsys.readouterr().err
    assert not fake.calls
    assert not (tmp_path / "reports").exists()


def test_a_missing_own_file_is_not_blamed_on_make_fixtures(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_own(tmp_path)
    (tmp_path / "my_cases" / "contract.pdf").unlink()

    assert run(bench, client, "--manifest", OWN) == 1

    error = capsys.readouterr().err
    assert "Missing files: my_cases/contract.pdf." in error
    assert "from the project folder" in error and "make fixtures" not in error
    assert not fake.calls


# --- case ids -------------------------------------------------------------------------------
# An id travels in a request header and in file listings. Some characters crash the script
# halfway through a run, so every id is checked before anything is sent.


def own_case(case_id: object) -> str:
    return (
        f'[[case]]\nid = {json.dumps(case_id)}\nkind = "pdf"\npath = "my_cases/contract.pdf"\n'
        'question = "What?"\nexpected = "x"\n'
    )


BAD_IDS = {
    "non-English letters": "sözleşme",
    "non-English digit": "case٣",
    "space": "my case",
    "colon": "a:b",
    "dot": "report.v2",
    "line break": "line\nbreak",
    "trailing line break": "contract\n",
    "number, not text": 5,
}


@pytest.mark.parametrize("name", BAD_IDS)
def test_an_unusable_case_id_stops_the_run_before_anything_is_sent(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    # The first case is fine: it must not be sent either.
    write_own(tmp_path, own_case("fine") + own_case(BAD_IDS[name]))

    # Choosing only the good case does not hide the bad one.
    assert run(bench, client, "--manifest", OWN, "--cases", "fine") == 1

    error = capsys.readouterr().err
    assert f"unusable case id {BAD_IDS[name]!r} in {OWN}" in error
    assert "English letters, numbers, underscores and hyphens" in error
    assert not fake.calls
    assert not (tmp_path / "reports").exists()


def test_every_allowed_kind_of_character_works_in_a_case_id(
    bench: ModuleType, client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    write_own(tmp_path, own_case("My-Report_2"))

    assert run(bench, client, "--manifest", OWN) == 0

    assert {r["case"] for r in saved(tmp_path)["results"]} == {"My-Report_2"}


# --- Git ------------------------------------------------------------------------------------


def test_git_ignores_everything_in_my_cases(tmp_path: Path) -> None:
    """Tried in a new repository that has only the project's ignore rules."""
    git = shutil.which("git")
    assert git is not None, "git is needed for this test"
    environment = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    shutil.copy(PROJECT / ".gitignore", tmp_path / ".gitignore")
    subprocess.run([git, "init", "-q"], cwd=tmp_path, env=environment, check=True)

    def ignored(path: str) -> bool:
        command = [git, "-c", f"core.excludesFile={os.devnull}", "check-ignore", "-q", path]
        result = subprocess.run(command, cwd=tmp_path, env=environment)
        assert result.returncode in (0, 1), json.dumps(command)
        return result.returncode == 0

    for path in ("my_cases/cases.toml", "my_cases/contract.pdf", "my_cases/deeper/photo.jpg"):
        assert ignored(path), path
    # Only the folder at the top is meant, and the project's own files stay tracked.
    for path in ("fixtures/manifest.toml", "scripts/make_fixtures.py", "tests/my_cases/a.toml"):
        assert not ignored(path), path
