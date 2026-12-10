"""Blocking, no-asyncio printing facade over the async printing API.

Find a printer once, keep the ``Printer`` and call its print methods::

    import timiniprint

    printer = timiniprint.find_printer()
    printer.print_file("label.png")
    printer.close()

Bluetooth work runs on one private event-loop thread, so these calls work with
or without a running event loop in the caller. They block until done.
"""
from __future__ import annotations

import asyncio
import atexit
import os
import tempfile
import threading
import weakref
from contextlib import contextmanager
from typing import Any, Callable, Coroutine, Iterator, Optional, TypeVar

from PIL import Image

from .devices import BluetoothEndpointResolver, PrinterCatalog, PrinterDevice
from .printing.builder import PrintJobBuilder
from .printing.connected import ConnectedPrinter, connect_printer
from .printing.errors import PrinterNotReadyError
from .printing.settings import PrintSettings
from .protocol import ProtocolJob
from .rendering.errors import DocumentReadError
from .rendering.formats import SUPPORTED_DOCUMENT_EXTENSIONS
from .transport.base import PrinterConnector
from .transport.bluetooth import BleakBluetoothConnector, BluetoothDiscovery

__all__ = [
    "DocumentReadError",
    "PrintSettings",
    "Printer",
    "PrinterConnectionError",
    "PrinterError",
    "PrinterNotFoundError",
    "PrinterNotReadyError",
    "UnsupportedDocumentError",
    "find_printer",
]

T = TypeVar("T")

_LOOP_THREAD_NAME = "timiniprint-simple"
_LOOP_START_TIMEOUT_SEC = 2.0


class PrinterError(Exception):
    """Base class for errors raised by this module itself."""


class PrinterNotFoundError(PrinterError):
    """The Bluetooth scan found no supported printer, or none with that name."""


class PrinterConnectionError(PrinterError):
    """Connecting or sending failed; the original error is ``__cause__``.

    A failed send may already have printed part of the job, so it is never
    retried here. The connection is dropped; the next print call opens a new one.
    """


class UnsupportedDocumentError(PrinterError, ValueError):
    """The file extension is not a supported image, PDF or text format."""


class _LoopThread:
    """One daemon thread running an event loop for all blocking calls."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        started = threading.Event()
        self._thread = threading.Thread(
            target=self._run, args=(started,), name=_LOOP_THREAD_NAME, daemon=True
        )
        self._thread.start()
        if not started.wait(_LOOP_START_TIMEOUT_SEC):
            raise RuntimeError("Printer event loop did not start")

    def _run(self, started: threading.Event) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.call_soon(started.set)
        self._loop.run_forever()

    def run(self, coroutine: Coroutine[Any, Any, T]) -> T:
        """Run a coroutine on the loop thread and block for its result."""
        if threading.current_thread() is self._thread:
            coroutine.close()
            raise RuntimeError("Blocking printer calls cannot run on the printer event-loop thread")
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result()
        except KeyboardInterrupt:
            future.cancel()
            raise


_loop_thread: Optional[_LoopThread] = None
_loop_thread_lock = threading.Lock()
_open_printers: "weakref.WeakSet[Printer]" = weakref.WeakSet()


def _shared_loop() -> _LoopThread:
    global _loop_thread
    with _loop_thread_lock:
        if _loop_thread is None:
            _loop_thread = _LoopThread()
        return _loop_thread


def _run(coroutine: Coroutine[Any, Any, T]) -> T:
    return _shared_loop().run(coroutine)


@atexit.register
def _close_open_printers() -> None:
    """Disconnect cleanly at exit so queued print data is not cut off."""
    for printer in list(_open_printers):
        try:
            printer.close()
        except Exception:
            pass


def _require_supported_document(path: str) -> None:
    extension = os.path.splitext(path)[1].lower()
    if extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported file type '{extension}'. Supported: "
            + ", ".join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))
        )
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input file not found: {path}")


@contextmanager
def _temporary_document(suffix: str, write: Callable[[str], None]) -> Iterator[str]:
    """Yield the path of a temporary document written by ``write``; remove it after."""
    handle, path = tempfile.mkstemp(suffix=suffix)
    os.close(handle)
    try:
        write(path)
        yield path
    finally:
        os.remove(path)


def _write_text(text: str) -> Callable[[str], None]:
    def write(path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)

    return write


class Printer:
    """One printer, with a blocking API and a connection managed on demand.

    Print calls connect when no connection is open and then keep it open, so
    consecutive prints do not reconnect. Call ``close()`` or use ``with`` to
    disconnect; a later print call connects again. Open connections are also
    closed at interpreter exit.

    Nothing is retried. If connecting or sending fails, ``PrinterConnectionError``
    is raised and the connection is dropped. ``PrinterNotReadyError`` (paper out,
    cover open, ...) and document errors leave the connection open.
    Calls on one instance are serialized; they block the calling thread.
    """

    def __init__(self, device: PrinterDevice, connector: PrinterConnector) -> None:
        """Wrap a resolved device; performs no I/O. Prefer ``find_printer()``."""
        self._device = device
        self._connector = connector
        self._connected: Optional[ConnectedPrinter] = None
        self._lock = threading.RLock()

    @property
    def name(self) -> str:
        """Advertised display name of the printer."""
        return self._device.display_name

    @property
    def device(self) -> PrinterDevice:
        """Resolved device; refined by connection setup while connected."""
        connected = self._connected
        return self._device if connected is None else connected.printer_device()

    @property
    def connected(self) -> bool:
        """Whether this object holds an open connection; the link is not probed."""
        return self._connected is not None

    def connect(self) -> None:
        """Open the connection now instead of on the first print call."""
        with self._lock:
            self._ensure_connected()

    def close(self) -> None:
        """Disconnect if connected. Safe to call repeatedly."""
        with self._lock:
            connected, self._connected = self._connected, None
            _open_printers.discard(self)
            if connected is not None:
                _run(connected.disconnect())

    def print_file(self, path: str, *, settings: Optional[PrintSettings] = None) -> None:
        """Print an image, PDF or text file, fitted to the printer's paper width.

        Raises ``UnsupportedDocumentError`` or ``FileNotFoundError`` before
        connecting, ``DocumentReadError`` for unreadable content, and
        ``ValueError`` for settings the printer cannot honour.
        """
        _require_supported_document(path)
        with self._lock:
            connected = self._ensure_connected()
            job = PrintJobBuilder(
                connected.printer_device(),
                settings=settings,
                runtime_capabilities=connected.print_capabilities(),
            ).build_from_file(path)
            self._send(connected, job)

    def print_text(self, text: str, *, settings: Optional[PrintSettings] = None) -> None:
        """Print plain text using the printer's text rendering."""
        with _temporary_document(".txt", _write_text(text)) as path:
            self.print_file(path, settings=settings)

    def print_image(self, image: Image.Image, *, settings: Optional[PrintSettings] = None) -> None:
        """Print an in-memory Pillow image."""
        with _temporary_document(".png", lambda path: image.save(path, format="PNG")) as path:
            self.print_file(path, settings=settings)

    def feed(self) -> None:
        """Advance the paper by the printer's standard feed, when supported."""
        with self._lock:
            connected = self._ensure_connected()
            self._guarded(connected, connected.feed())

    def __enter__(self) -> "Printer":
        self.connect()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def _ensure_connected(self) -> ConnectedPrinter:
        if self._connected is None:
            try:
                self._connected = _run(connect_printer(self._device, self._connector))
            except Exception as error:
                raise PrinterConnectionError(f"Could not connect to {self.name}: {error}") from error
            _open_printers.add(self)
        return self._connected

    def _send(self, connected: ConnectedPrinter, job: ProtocolJob) -> None:
        self._guarded(connected, connected.send_job(job))

    def _guarded(self, connected: ConnectedPrinter, operation: Coroutine[Any, Any, None]) -> None:
        """Run a printer operation; on a non-printer-status failure drop the connection."""
        try:
            _run(operation)
        except PrinterNotReadyError:
            raise
        except Exception as error:
            self._drop_connection(connected)
            raise PrinterConnectionError(
                f"Sending to {self.name} failed; the job may be partly printed: {error}"
            ) from error

    def _drop_connection(self, connected: ConnectedPrinter) -> None:
        self._connected = None
        _open_printers.discard(self)
        try:
            _run(connected.disconnect())
        except Exception:
            pass


async def _scan_for_device(name_or_address: Optional[str], timeout: float) -> PrinterDevice:
    catalog = PrinterCatalog.load()
    devices = await BluetoothDiscovery(catalog).scan_devices(timeout=timeout)
    if not devices:
        raise PrinterNotFoundError("No supported printers found")
    if name_or_address is None:
        return devices[0]
    device = BluetoothEndpointResolver(catalog).select_device(devices, name_or_address)
    if device is None:
        found = ", ".join(sorted(candidate.display_name for candidate in devices))
        raise PrinterNotFoundError(f"No printer matches '{name_or_address}'. Found: {found}")
    return device


def find_printer(name_or_address: Optional[str] = None, *, timeout: float = 5.0) -> Printer:
    """Scan Bluetooth once and return a ``Printer`` without connecting to it.

    ``None`` selects the first supported printer found. ``timeout`` is the scan
    duration in seconds. Keep the returned object: each call scans again.
    Raises ``PrinterNotFoundError`` when nothing matches.
    """
    device = _run(_scan_for_device(name_or_address, timeout))
    return Printer(device, BleakBluetoothConnector())
