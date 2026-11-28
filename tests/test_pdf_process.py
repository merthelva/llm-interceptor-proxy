"""Tests the separate process that PDF work runs in: results, time limit, crashes, slots.

These tests start real processes, so the jobs below must be top-level functions, and the
time limits leave room for a process to start on a slow computer.

JS analogy: tests for a Web Worker wrapper that must always `terminate()` a stuck worker.
"""

# F811: pytest passes the imported `fake` fixture in by argument name, which the linter
# reads as defining the name twice.
# ruff: noqa: F811

import asyncio
import json
import os
import time
from pathlib import Path

import pytest
import respx
from fastapi.testclient import TestClient
from test_pdf_analysis import SENTENCE, build, document, post, request_with, text
from test_pipeline import fake, records  # noqa: F401

from llm_interceptor_proxy.pdf_process import (
    MAX_PDF_PROCESSES,
    PdfJobError,
    PdfRunner,
    TimeBudget,
)
from llm_interceptor_proxy.policy import AppConfig, PdfRules, load_config

# --- jobs that run in the other process -----------------------------------------------------


def whoami(value: str) -> tuple[int, str]:
    return os.getpid(), value


def endless(pid_file: str) -> None:
    Path(pid_file).write_text(str(os.getpid()))
    while True:
        time.sleep(0.05)


def busy_forever(pid_file: str) -> None:
    """Never sleeps or hands over control, like a library stuck in a calculation."""
    Path(pid_file).write_text(str(os.getpid()))
    while True:
        pass


def nap(seconds: float) -> tuple[float, float]:
    started = time.time()
    time.sleep(seconds)
    return started, time.time()


def fail(message: str) -> None:
    raise ValueError(message)


def die(code: int) -> None:
    os._exit(code)


def large(size: int) -> bytes:
    return b"x" * size


def unsendable() -> object:
    return lambda: None  # cannot be packaged to cross between processes


# --- helpers --------------------------------------------------------------------------------


def run(function, *args, limit: float = 30, runner: PdfRunner | None = None):
    async def call():
        return await (runner or PdfRunner()).run(TimeBudget(limit), function, *args)

    return asyncio.run(call())


def is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)  # signal 0 sends nothing: it only asks whether the process exists
    except ProcessLookupError:
        return False
    return True


# --- results and failures -------------------------------------------------------------------


def test_the_job_runs_in_another_process() -> None:
    pid, value = run(whoami, "hello")
    assert value == "hello"
    assert pid != os.getpid()


def test_a_large_result_comes_back() -> None:
    # Far more than a pipe holds: reading only after the process exits would hang.
    assert len(run(large, 20_000_000)) == 20_000_000


def test_an_error_in_the_job_is_reported_with_its_type() -> None:
    with pytest.raises(PdfJobError, match="^ValueError: bad page$"):
        run(fail, "bad page")


def test_a_long_error_message_is_shortened() -> None:
    with pytest.raises(PdfJobError) as raised:
        run(fail, "x" * 5000)
    assert len(str(raised.value)) == 300


def test_a_process_that_dies_is_reported() -> None:
    with pytest.raises(PdfJobError, match=r"ended without a result \(exit code 7\)"):
        run(die, 7)


def test_a_result_that_cannot_be_sent_back_is_reported() -> None:
    with pytest.raises(PdfJobError, match="pickle"):
        run(unsendable)


# --- the time limit -------------------------------------------------------------------------


@pytest.mark.parametrize("job", [endless, busy_forever])
def test_a_job_over_the_limit_is_stopped(job, tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    started = time.monotonic()
    with pytest.raises(PdfJobError, match=r"timed out \(limit 3 s per PDF\)"):
        run(job, str(pid_file), limit=3)
    assert 3 <= time.monotonic() - started < 6
    assert not is_running(int(pid_file.read_text()))


def test_all_jobs_for_one_pdf_share_the_limit() -> None:
    async def two_jobs() -> TimeBudget:
        runner, budget = PdfRunner(), TimeBudget(5)
        await runner.run(budget, nap, 2)
        assert 2 <= budget.used_s < 5
        # Alone this would fit in 5 s, but only what the first job left is available.
        with pytest.raises(PdfJobError, match="timed out"):
            await runner.run(budget, nap, 4)
        return budget

    assert asyncio.run(two_jobs()).remaining_s <= 0


def test_a_used_up_limit_starts_nothing(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"

    async def call() -> None:
        budget = TimeBudget(10)
        budget.used_s = 10
        await PdfRunner().run(budget, endless, str(pid_file))

    with pytest.raises(PdfJobError, match="timed out"):
        asyncio.run(call())
    assert not pid_file.exists()


# --- how many at once -----------------------------------------------------------------------


def test_at_most_two_processes_run_at_once() -> None:
    async def four_jobs() -> list[tuple[float, float]]:
        runner = PdfRunner()
        jobs = [runner.run(TimeBudget(30), nap, 1.5) for _ in range(4)]
        return await asyncio.gather(*jobs)

    spans = asyncio.run(four_jobs())
    most = max(sum(start <= moment < end for start, end in spans) for moment, _ in spans)
    assert MAX_PDF_PROCESSES == 2
    assert most == 2


def test_waiting_for_a_slot_does_not_use_the_limit() -> None:
    async def second_job() -> TimeBudget:
        runner, budget = PdfRunner(max_processes=1), TimeBudget(3)
        first = asyncio.create_task(runner.run(TimeBudget(30), nap, 4))
        await asyncio.sleep(0)  # lets the first job take the slot
        await runner.run(budget, nap, 0.1)  # waits longer than its whole limit
        await first
        return budget

    assert asyncio.run(second_job()).used_s < 3


def test_the_server_keeps_working_while_a_job_runs() -> None:
    async def count_ticks() -> int:
        job = asyncio.create_task(PdfRunner().run(TimeBudget(30), nap, 1.5))
        ticks = 0
        while not job.done():
            await asyncio.sleep(0.05)
            ticks += 1
        await job
        return ticks

    assert asyncio.run(count_ticks()) >= 15


def test_cancelling_stops_the_process_and_frees_the_slot(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"

    async def cancel_then_reuse() -> tuple[int, float]:
        runner = PdfRunner(max_processes=1)
        job = asyncio.create_task(runner.run(TimeBudget(20), endless, str(pid_file)))
        while not (pid_file.exists() and pid_file.read_text()):
            await asyncio.sleep(0.05)
        started = time.monotonic()
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        took = time.monotonic() - started
        pid = int(pid_file.read_text())
        assert not is_running(pid)
        await asyncio.wait_for(runner.run(TimeBudget(20), nap, 0), timeout=10)
        return pid, took

    _, took = asyncio.run(cancel_then_reuse())
    assert took < 5  # stopped because it was cancelled, not by the 20 s limit


# --- settings -------------------------------------------------------------------------------


def test_the_limit_is_120_seconds_in_code_and_settings_file() -> None:
    assert PdfRules().time_limit_s == 120
    settings_file = Path(__file__).parents[1] / "optimizer.toml"
    assert "\ntime_limit_s = 120\n" in settings_file.read_text()
    assert load_config(settings_file).pdf.time_limit_s == 120


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan")])
def test_a_limit_that_would_not_limit_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        PdfRules(time_limit_s=bad)


# --- in the pipeline, with real processes ---------------------------------------------------

PDF = build(text(SENTENCE))


def test_a_pdf_over_the_limit_is_sent_unchanged(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    app = client.app
    app.state.config = AppConfig(pdf=PdfRules(time_limit_s=0.001))  # type: ignore[union-attr]
    body = request_with(document(PDF))

    post(client, body)

    [decision] = records(tmp_path)[0]["decisions"]
    assert (decision["action"], decision["reason"]) == (
        "error",
        "PDF processing timed out (limit 0.001 s per PDF)",
    )
    assert json.loads(fake["messages"].calls.last.request.content) == body


def test_reading_and_building_both_run_in_the_process_with_one_limit(
    client: TestClient, fake: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, TimeBudget]] = []
    real = PdfRunner.run

    async def spy(self, budget, function, *args):
        calls.append((function.__name__, budget))
        return await real(self, budget, function, *args)

    monkeypatch.setattr(PdfRunner, "run", spy)
    post(client, request_with(document(PDF)))

    assert [name for name, _ in calls] == ["analyze_pdf", "build_output"]
    assert calls[0][1] is calls[1][1]
    assert calls[0][1].limit_s == 120
    assert calls[0][1].used_s > 0
