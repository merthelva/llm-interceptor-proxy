"""Runs PDF work in a separate process, which is stopped if it takes too long.

A crafted or very dense PDF can keep the PDF libraries busy for a long time. A Python thread
cannot be stopped from outside, but a process can. This limits time and how many jobs run at
once. It does not limit memory.

JS analogy: running a job in a Web Worker so that `worker.terminate()` can end it.
"""

import asyncio
import multiprocessing
import threading
import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

MAX_PDF_PROCESSES = 2

# How often the waiting thread looks up from the pipe to see whether it should give up.
_CHECK_EVERY_S = 0.1
_EXIT_WAIT_S = 5.0
_MAX_REASON_LENGTH = 300


class PdfJobError(Exception):
    """The job gave no result. The message is meant for the request log."""


class TimeBudget:
    """The running time one PDF may use, shared by all the jobs done for it."""

    def __init__(self, limit_s: float) -> None:
        self.limit_s = limit_s
        self.used_s = 0.0

    @property
    def remaining_s(self) -> float:
        return self.limit_s - self.used_s

    def timed_out(self) -> PdfJobError:
        return PdfJobError(f"PDF processing timed out (limit {self.limit_s:g} s per PDF)")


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
    function: Callable[..., Any], args: tuple, budget: TimeBudget, stop: threading.Event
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
                raise PdfJobError("PDF processing was cancelled")
            left = deadline - time.monotonic()
            if left <= 0:
                raise budget.timed_out()
            if receive.poll(min(left, _CHECK_EVERY_S)):
                break
        # The answer must be read before waiting for the process to exit: a large one does
        # not fit in the pipe, and the process cannot finish until it has been read.
        try:
            succeeded, value = receive.recv()
        except EOFError:
            process.join(_EXIT_WAIT_S)
            raise PdfJobError(
                f"PDF process ended without a result (exit code {process.exitcode})"
            ) from None
        if not succeeded:
            raise PdfJobError(value)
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


class PdfRunner:
    """Hands out the process slots. One runner is shared by all requests."""

    def __init__(self, max_processes: int = MAX_PDF_PROCESSES) -> None:
        # Like a pool of N tickets: a job waits until one is free.
        self._slots = asyncio.Semaphore(max_processes)

    async def run(self, budget: TimeBudget, function: Callable[..., Any], *args: Any) -> Any:
        """`function` must be defined at the top level of a module, so a new process finds it."""
        async with self._slots:  # waiting here does not use up the PDF's time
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
