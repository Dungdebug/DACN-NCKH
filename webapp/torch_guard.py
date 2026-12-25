"""
Main-thread PyTorch dispatcher for Windows / Python 3.15 + PyTorch 2.14+ safety.

On Windows with Python 3.15 + PyTorch 2.14.1+cu126, calling `torch.load()` or CUDA/ATen
tensor creation from any non-main thread (such as FastAPI/AnyIO sync endpoint worker threads
or `ThreadPoolExecutor` / `asyncio.to_thread` workers) triggers a native C++ access violation
(`0xC0000005`).

When running under Uvicorn, the asyncio event loop lives on the main thread. Registering that
loop via `register_main_loop()` at FastAPI startup allows worker threads to marshal short
PyTorch operations cleanly onto the main thread with zero overhead when already on the main
thread and zero lock-inversion deadlocks.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
import threading
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")

_MAIN_THREAD_ID: int = threading.main_thread().ident or threading.get_ident()
_MAIN_LOOP: Optional[asyncio.AbstractEventLoop] = None
_LOOP_LOCK = threading.Lock()


def is_torch_main_thread() -> bool:
    """Return True when already on the main thread OR no main-thread event loop is active to dispatch to."""
    if threading.get_ident() == _MAIN_THREAD_ID:
        return True
    with _LOOP_LOCK:
        loop = _MAIN_LOOP
    return loop is None or loop.is_closed() or not loop.is_running()


def register_main_loop(loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
    """Register the main-thread asyncio event loop (call from FastAPI startup)."""
    global _MAIN_LOOP
    if threading.get_ident() != _MAIN_THREAD_ID:
        return
    if loop is None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
    with _LOOP_LOCK:
        _MAIN_LOOP = loop


def run_on_torch_thread(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """
    Execute `fn(*args, **kwargs)` on the main thread where PyTorch was imported.

    - Already on main thread: runs directly (re-entrant, zero overhead).
    - On a worker thread with an active main-thread asyncio loop: dispatches via
      `loop.call_soon_threadsafe` and awaits the result synchronously.
    - Otherwise (standalone non-server script): runs directly.
    """
    if threading.get_ident() == _MAIN_THREAD_ID:
        return fn(*args, **kwargs)

    with _LOOP_LOCK:
        loop = _MAIN_LOOP

    if loop is None or loop.is_closed() or not loop.is_running():
        return fn(*args, **kwargs)

    fut: Future[T] = Future()

    def _invoke() -> None:
        if fut.cancelled():
            return
        try:
            res = fn(*args, **kwargs)
        except BaseException as exc:
            fut.set_exception(exc)
        else:
            fut.set_result(res)

    loop.call_soon_threadsafe(_invoke)
    return fut.result()
