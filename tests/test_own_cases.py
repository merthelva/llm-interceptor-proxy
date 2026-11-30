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
import io
import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import respx
from fastapi.testclient import TestClient
from PIL import Image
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


# --- which files a case may name ------------------------------------------------------------
# A case file can come from someone else. Whatever it names is sent to Anthropic, even in the
# free count mode, so it must not be able to name just any file on this computer.

PRIVATE_TEXT = b"made-up-private-line: do not send\n"


def one_case(path: str, kind: str = "pdf", case_id: str = "contract") -> str:
    return (
        f'[[case]]\nid = "{case_id}"\nkind = "{kind}"\npath = {json.dumps(path)}\n'
        'question = "What?"\nexpected = "x"\n'
    )


def refused(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    root: Path,
    capsys: pytest.CaptureFixture[str],
    *argv: str,
) -> str:
    """The run stops before anything is sent or saved. Returns the error message."""
    assert run(bench, client, "--manifest", OWN, *argv) == 1
    assert not fake.calls
    assert not (root / "reports").exists()
    output = capsys.readouterr()
    assert "made-up-private-line" not in output.out + output.err
    return output.err


@pytest.mark.parametrize("way", ["full path", "dot dot", "shortcut inside the project"])
def test_a_case_cannot_name_a_file_outside_the_project(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    capsys: pytest.CaptureFixture[str],
    way: str,
) -> None:
    outside = tmp_path_factory.mktemp("elsewhere") / "outside.pdf"
    outside.write_bytes(MINE)  # a real PDF: only where it is can be the reason
    path = str(outside)
    if way == "dot dot":
        path = os.path.relpath(outside, tmp_path)
    write_own(tmp_path, one_case(path))
    if way == "shortcut inside the project":
        (tmp_path / "my_cases" / "link.pdf").symlink_to(outside)
        path = "my_cases/link.pdf"
        write_own(tmp_path, one_case(path))

    error = refused(bench, client, fake, tmp_path, capsys)

    assert f"{path} is outside the project folder" in error


@pytest.mark.parametrize(
    ("name", "kind", "content"),
    [
        ("notes.pdf", "pdf", PRIVATE_TEXT),
        ("notes.txt", "pdf", PRIVATE_TEXT),
        ("empty.pdf", "pdf", b""),
        ("late.pdf", "pdf", PRIVATE_TEXT + b"%PDF-1.7\n"),
        ("short.pdf", "pdf", b"%PDF"),
        ("notes.png", "image", PRIVATE_TEXT),
        ("png-inside.jpg", "image", picture_bytes()),
        ("pdf-inside.png", "image", MINE),
        ("sound.webp", "image", b"RIFF\x00\x00\x00\x00WAVEfmt "),
    ],
)
def test_a_case_file_must_start_like_what_it_claims_to_be(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    kind: str,
    content: bytes,
) -> None:
    write_own(tmp_path, one_case(f"my_cases/{name}", kind))
    (tmp_path / "my_cases" / name).write_bytes(content)

    error = refused(bench, client, fake, tmp_path, capsys)

    assert f"my_cases/{name} does not start like" in error


def test_one_refused_file_stops_the_whole_run_before_the_good_one_is_sent(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_own(
        tmp_path,
        one_case("my_cases/contract.pdf", case_id="good")
        + one_case("my_cases/notes.pdf", case_id="bad"),
    )
    (tmp_path / "my_cases" / "notes.pdf").write_bytes(PRIVATE_TEXT)

    assert "my_cases/notes.pdf" in refused(bench, client, fake, tmp_path, capsys)


def test_full_mode_refuses_a_file_before_asking_to_pay(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_own(tmp_path, one_case("my_cases/notes.pdf"))
    (tmp_path / "my_cases" / "notes.pdf").write_bytes(PRIVATE_TEXT)
    asked: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or "y")

    refused(bench, client, fake, tmp_path, capsys, "--mode", "full")

    assert not asked


@pytest.mark.parametrize(
    ("name", "image_format"),
    [("a.jpg", "JPEG"), ("a.JPEG", "JPEG"), ("a.png", "PNG"), ("a.gif", "GIF"), ("a.webp", "WEBP")],
)
def test_every_supported_image_type_is_still_accepted(
    bench: ModuleType,
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    name: str,
    image_format: str,
) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (40, 30), "navy").save(buffer, image_format)
    write_own(tmp_path, one_case(f"my_cases/{name}", "image"))
    (tmp_path / "my_cases" / name).write_bytes(buffer.getvalue())

    assert run(bench, client, "--manifest", OWN) == 0


def test_the_project_folder_is_where_the_script_lives_not_where_it_is_run(
    scripts: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Run from the home folder, "inside the current folder" would allow nearly everything.
    monkeypatch.chdir(tmp_path)

    assert importlib.import_module("benchmark").PROJECT_DIR == PROJECT


# --- Git ------------------------------------------------------------------------------------


@pytest.fixture
def ignored(tmp_path: Path) -> Callable[[str], bool]:
    """Asks Git, in a new repository that has only the project's ignore rules."""
    git = shutil.which("git")
    assert git is not None, "git is needed for this test"
    environment = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    shutil.copy(PROJECT / ".gitignore", tmp_path / ".gitignore")
    subprocess.run([git, "init", "-q"], cwd=tmp_path, env=environment, check=True)

    def ask(path: str) -> bool:
        command = [git, "-c", f"core.excludesFile={os.devnull}", "check-ignore", "-q", path]
        result = subprocess.run(command, cwd=tmp_path, env=environment)
        assert result.returncode in (0, 1), json.dumps(command)
        return result.returncode == 0

    return ask


# The proxy and the scripts write into whatever folder they are started from.
@pytest.mark.parametrize("start", ["", "scripts/", "src/", "src/llm_interceptor_proxy/", "a/b/c/"])
@pytest.mark.parametrize(
    "written",
    [
        "logs/requests.jsonl",
        "reports/benchmark-1.json",
        "reports/metadata/bloated.pdf",
        "screenshots/shot.png",
        "my_cases/cases.toml",
        "my_cases/deeper/photo.jpg",
    ],
)
def test_git_ignores_private_folders_wherever_they_appear(
    ignored: Callable[[str], bool], start: str, written: str
) -> None:
    assert ignored(start + written)


@pytest.mark.parametrize(
    "path",
    [
        "debug/20261201-101010-0a1b2c/original_request.json",
        "scripts/debug/20261201-101010-0a1b2c/originals/m0.b0.pdf",
        "src/debug/20261201-101010-0a1b2c/decisions.json",
        # Here the proxy's debug folder IS the source folder of the same name.
        "src/llm_interceptor_proxy/debug/20261201-101010-0a1b2c/original_request.json",
        "src/llm_interceptor_proxy/debug/debug/20261201-101010-0a1b2c/decisions.json",
        ".claude/settings.json",
        "scripts/.claude/notes.md",
    ],
)
def test_git_ignores_debug_files_and_local_tool_settings(
    ignored: Callable[[str], bool], path: str
) -> None:
    assert ignored(path)


@pytest.mark.parametrize(
    "path",
    [
        "src/llm_interceptor_proxy/debug/__init__.py",
        "src/llm_interceptor_proxy/debug/routes.py",
        "src/llm_interceptor_proxy/debug/a_new_module.py",
        "src/llm_interceptor_proxy/debug/templates/detail.html",
        "src/llm_interceptor_proxy/storage.py",
        "scripts/templates/report.html",
        "scripts/make_fixtures.py",
        "fixtures/manifest.toml",
        "tests/test_debug_viewer.py",
        "docs_example.md",
        "optimizer.toml",
    ],
)
def test_git_still_sees_the_projects_own_files(ignored: Callable[[str], bool], path: str) -> None:
    assert not ignored(path)
