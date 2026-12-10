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

import atexit
import os
import tempfile
import threading
import weakref
from typing import Any, Coroutine, Optional, TypeVar

from PIL import Image

from .background_loop import BleLoop
from .devices import PrinterCatalog, PrinterDevice
from .printing.connected import ConnectedPrinter, connect_printer
from .printing.errors import PrinterNotReadyError
from .printing.settings import PrintSettings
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

# Raised while building a job, before anything is sent: the connection stays usable.
_DOCUMENT_ERRORS = (ValueError, FileNotFoundError, DocumentReadError)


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


_loop: Optional[BleLoop] = None
_loop_lock = threading.Lock()
_open_printers: "weakref.WeakSet[Printer]" = weakref.WeakSet()


def _run(coroutine: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine on the shared background loop and block for its result."""
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = BleLoop()
    future = _loop.submit(coroutine)
    try:
        return future.result()
    except KeyboardInterrupt:
        future.cancel()
        raise


@atexit.register
def _close_open_printers() -> None:
    """Disconnect cleanly at exit so queued print data is not cut off."""
    for printer in list(_open_printers):
        try:
            printer.close()
        except Exception:
            pass


def _require_supported_extension(path: str) -> None:
    extension = os.path.splitext(path)[1].lower()
    if extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported file type '{extension}'. Supported: "
            + ", ".join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))
        )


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

        Raises ``UnsupportedDocumentError`` before connecting. Once connected,
        ``FileNotFoundError``, ``DocumentReadError`` (unreadable content) and
        ``ValueError`` (settings the printer cannot honour) are raised before
        anything is sent.
        """
        _require_supported_extension(path)
        with self._lock:
            connected = self._ensure_connected()
            self._guarded(connected, connected.print_file(path, settings=settings))

    def print_text(self, text: str, *, settings: Optional[PrintSettings] = None) -> None:
        """Print plain text using the printer's text rendering."""
        with self._lock:
            connected = self._ensure_connected()
            self._guarded(connected, connected.print_text(text, settings=settings))

    def print_image(self, image: Image.Image, *, settings: Optional[PrintSettings] = None) -> None:
        """Print an in-memory Pillow image."""
        handle, path = tempfile.mkstemp(suffix=".png")
        os.close(handle)
        try:
            image.save(path, format="PNG")
            self.print_file(path, settings=settings)
        finally:
            os.remove(path)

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

    def _guarded(self, connected: ConnectedPrinter, operation: Coroutine[Any, Any, None]) -> None:
        """Run a printer operation; drop the connection unless the failure is benign."""
        try:
            _run(operation)
        except (PrinterNotReadyError,) + _DOCUMENT_ERRORS:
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


def find_printer(name_or_address: Optional[str] = None) -> Printer:
    """Scan Bluetooth once and return a ``Printer`` without connecting to it.

    ``None`` selects the first supported printer found. Keep the returned
    object: each call scans again, for about five seconds.
    Raises ``PrinterNotFoundError`` when nothing matches.
    """
    discovery = BluetoothDiscovery(PrinterCatalog.load())
    try:
        device = _run(discovery.resolve_device(name_or_address))
    except RuntimeError as error:
        raise PrinterNotFoundError(str(error)) from error
    return Printer(device, BleakBluetoothConnector())
