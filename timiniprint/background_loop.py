"""Event loop on a daemon thread, for callers that must not block on asyncio."""
from __future__ import annotations

import asyncio
import threading


class BleLoop:
    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_ready = threading.Event()
        self._shutdown_timeout = 2.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._loop_ready.wait(timeout=2.0):
            raise RuntimeError("BLE event loop did not start")

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        self._loop_ready.set()
        try:
            loop.run_forever()
            pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.run_until_complete(self._shutdown_default_executor(loop))
        finally:
            loop.close()
            asyncio.set_event_loop(None)

    async def _shutdown_default_executor(self, loop: asyncio.AbstractEventLoop) -> None:
        try:
            await loop.shutdown_default_executor(timeout=self._shutdown_timeout)
        except TypeError:
            await loop.shutdown_default_executor()

    def submit(self, coro, callback=None):
        self._loop_ready.wait()
        loop = self._loop
        if loop is None or loop.is_closed():
            coro.close()
            raise RuntimeError("BLE event loop is closed")
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        if callback:
            future.add_done_callback(callback)
        return future

    def shutdown(self, timeout: float = 2.0) -> None:
        self._loop_ready.wait(timeout)
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        self._shutdown_timeout = timeout
        loop.call_soon_threadsafe(loop.stop)
        self._thread.join(timeout + 0.2)
