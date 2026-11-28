"""Runs risky parsing work (PDFs, web pages) in a separate process with limits.

A crafted or very dense file can keep the parsing libraries busy for a long time, or make
them use gigabytes of memory. A Python thread cannot be stopped from outside, but a process
can. This limits running time, how many jobs run at once and, when asked, memory.

The memory limit is checked about every 0.1 s, so it is not a hard wall: a process can go
somewhat past it before the next check stops it.

JS analogy: running a job in a Web Worker so that `worker.terminate()` can end it.
"""

import asyncio
import multiprocessing
import threading
import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

import psutil

MAX_JOB_PROCESSES = 2

# How often the waiting thread looks up from the pipe to check time and memory.
_CHECK_EVERY_S = 0.1
_EXIT_WAIT_S = 5.0
_MAX_REASON_LENGTH = 300
_MB = 1_000_000


class JobError(Exception):
    """The job gave no result. The message is meant for the request log."""


class Budget:
    """What one PDF or web page may use. All the jobs done for it share the running time."""

    def __init__(
        self,
        limit_s: float,
        subject: str = "PDF",
        unit: str = "PDF",
        memory_limit_mb: int | None = None,
    ) -> None:
        self.limit_s = limit_s
        self.used_s = 0.0
        self.subject = subject  # starts the error messages
        self.unit = unit  # what the limits apply to
        self.memory_limit_mb = memory_limit_mb  # None: memory is not watched

    @property
    def remaining_s(self) -> float:
        return self.limit_s - self.used_s

    def error(self, what_happened: str) -> JobError:
        return JobError(f"{self.subject} {what_happened}")

    def timed_out(self) -> JobError:
        return self.error(f"processing timed out (limit {self.limit_s:g} s per {self.unit})")


def _check_memory(pid: int, budget: Budget) -> None:
    """Raise if the process holds more memory than allowed, or if that cannot be checked."""
    if budget.memory_limit_mb is None:
        return
    try:
        used = psutil.Process(pid).memory_info().rss  # memory held in RAM right now
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return  # it has just ended; reading the pipe will show how
    except psutil.Error:
        # Never let a job with a limit run unwatched.
        raise budget.error("processing stopped: its memory use could not be checked") from None
    if used > budget.memory_limit_mb * _MB:
        limit = f"limit {budget.memory_limit_mb} MB per {budget.unit}"
        raise budget.error(f"processing used too much memory ({limit})")


def _child(pipe: Connection, function: Callable[..., Any], args: tuple) -> None:
    """Runs inside the new process: do the job and send back the result, or why it failed."""
    try:
        try:
            pipe.send((True, function(*args)))
        except Exception as error:
            # Sent as text: not every exception object survives the trip between processes.
            pipe.send((False, f"{type(error).__name__}: {error}"[:_MAX_REASON_LENGTH]))
    finally:
        pipe.close()


def _run_job(
    function: Callable[..., Any], args: tuple, budget: Budget, stop: threading.Event
) -> Any:
    """Start a process, wait for its answer, and never leave it running."""
    if budget.remaining_s <= 0:
        raise budget.timed_out()
    # "spawn" starts a clean Python. Copying a running multi-threaded server ("fork") is unsafe.
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    # daemon: if the server shuts down normally, the process is ended with it.
    process = context.Process(target=_child, args=(send, function, args), daemon=True)
    started = time.monotonic()
    deadline = started + budget.remaining_s
    try:
        process.start()
        # Close our copy of the sending end, so a dead process shows up as "end of data".
        send.close()
        while True:
            if stop.is_set():
                raise budget.error("processing was cancelled")
            left = deadline - time.monotonic()
            if left <= 0:
                raise budget.timed_out()
            assert process.pid is not None  # it has started
            _check_memory(process.pid, budget)
            if receive.poll(min(left, _CHECK_EVERY_S)):
                break
        # The answer must be read before waiting for the process to exit: a large one does
        # not fit in the pipe, and the process cannot finish until it has been read.
        try:
            succeeded, value = receive.recv()
        except EOFError:
            process.join(_EXIT_WAIT_S)
            raise budget.error(
                f"process ended without a result (exit code {process.exitcode})"
            ) from None
        if not succeeded:
            raise JobError(value)
        process.join(_EXIT_WAIT_S)
        return value
    finally:
        budget.used_s += time.monotonic() - started
        if process.pid is not None:  # it did start
            if process.is_alive():
                process.kill()
            process.join(_EXIT_WAIT_S)
        send.close()
        receive.close()


class JobRunner:
    """Hands out the process slots. One runner is shared by all requests."""

    def __init__(self, max_processes: int = MAX_JOB_PROCESSES) -> None:
        # Like a pool of N tickets: a job waits until one is free.
        self._slots = asyncio.Semaphore(max_processes)

    async def run(self, budget: Budget, function: Callable[..., Any], *args: Any) -> Any:
        """`function` must be defined at the top level of a module, so a new process finds it."""
        async with self._slots:  # waiting here does not use up the job's time
            stop = threading.Event()
            # A thread does the waiting, so other requests keep streaming meanwhile.
            job = asyncio.ensure_future(asyncio.to_thread(_run_job, function, args, budget, stop))
            try:
                return await asyncio.shield(job)
            except asyncio.CancelledError:
                # Keep the slot until the process is really gone.
                stop.set()
                await asyncio.wait([job])
                if not job.cancelled():
                    job.exception()  # marks the error as seen, so asyncio does not warn
                raise
