from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import List, Optional

import pytest
from PIL import Image

import timiniprint
from timiniprint import simple
from timiniprint.devices import PrinterCatalog, PrinterDevice
from timiniprint.printing.errors import PrinterNotReadyError
from timiniprint.protocol import ProtocolJob
from timiniprint.protocol.status import PrinterStatusCode
from timiniprint.transport.bluetooth import BluetoothDiscovery, BluetoothScanResult
from timiniprint.simple import (
    Printer,
    PrinterConnectionError,
    PrinterNotFoundError,
    UnsupportedDocumentError,
    find_printer,
)


class FakeConnection:
    def __init__(self, send_error: Optional[BaseException] = None) -> None:
        self.sent_jobs: List[ProtocolJob] = []
        self.disconnects = 0
        self.send_error = send_error
        self.send_threads: List[str] = []

    async def send(self, job: ProtocolJob) -> None:
        self.send_threads.append(threading.current_thread().name)
        if self.send_error is not None:
            raise self.send_error
        self.sent_jobs.append(job)

    async def disconnect(self) -> None:
        self.disconnects += 1


class FakeConnector:
    def __init__(self, connect_error: Optional[BaseException] = None) -> None:
        self.connections: List[FakeConnection] = []
        self.connect_error = connect_error
        self.next_send_error: Optional[BaseException] = None

    async def connect(self, device: PrinterDevice) -> FakeConnection:
        if self.connect_error is not None:
            raise self.connect_error
        connection = FakeConnection(send_error=self.next_send_error)
        self.next_send_error = None
        self.connections.append(connection)
        return connection


class FakeDiscovery(BluetoothDiscovery):
    devices: List[PrinterDevice] = []
    scans = 0

    async def scan_report(self, **_options: object) -> BluetoothScanResult:
        type(self).scans += 1
        return BluetoothScanResult(devices=list(type(self).devices), failures=[], raw_endpoints=[])


@pytest.fixture
def device() -> PrinterDevice:
    return PrinterCatalog.load().device_from_profile("x6h")


@pytest.fixture
def image_path(tmp_path: Path) -> str:
    path = tmp_path / "input.png"
    Image.new("L", (64, 32), color=0).save(path)
    return str(path)


@pytest.fixture
def discovery(monkeypatch: pytest.MonkeyPatch) -> type:
    FakeDiscovery.devices = []
    FakeDiscovery.scans = 0
    monkeypatch.setattr(simple, "BluetoothDiscovery", FakeDiscovery)
    monkeypatch.setattr(simple, "BleakBluetoothConnector", FakeConnector)
    return FakeDiscovery


def sent_job_count(connector: FakeConnector) -> int:
    return sum(len(connection.sent_jobs) for connection in connector.connections)


def test_print_file_connects_on_demand_and_reuses_the_connection(
    device: PrinterDevice, image_path: str
) -> None:
    connector = FakeConnector()
    printer = Printer(device, connector)
    assert not printer.connected

    printer.print_file(image_path)
    printer.print_file(image_path)

    assert printer.connected
    assert len(connector.connections) == 1
    assert len(connector.connections[0].sent_jobs) == 2
    assert all(len(job.payload) > 0 for job in connector.connections[0].sent_jobs)
    printer.close()


def test_printing_runs_on_the_background_loop_thread(device: PrinterDevice, image_path: str) -> None:
    connector = FakeConnector()
    with Printer(device, connector) as printer:
        printer.print_file(image_path)
    assert connector.connections[0].send_threads
    assert threading.current_thread().name not in connector.connections[0].send_threads


def test_context_manager_connects_and_disconnects(device: PrinterDevice) -> None:
    connector = FakeConnector()
    with Printer(device, connector) as printer:
        assert printer.connected
    assert not printer.connected
    assert connector.connections[0].disconnects == 1


def test_close_is_idempotent_and_next_print_connects_again(
    device: PrinterDevice, image_path: str
) -> None:
    connector = FakeConnector()
    printer = Printer(device, connector)
    printer.print_file(image_path)
    printer.close()
    printer.close()
    printer.print_file(image_path)
    printer.close()

    assert len(connector.connections) == 2
    assert [connection.disconnects for connection in connector.connections] == [1, 1]


def test_send_failure_is_not_retried_and_drops_the_connection(
    device: PrinterDevice, image_path: str
) -> None:
    connector = FakeConnector()
    connector.next_send_error = OSError("link lost")
    printer = Printer(device, connector)

    with pytest.raises(PrinterConnectionError) as raised:
        printer.print_file(image_path)

    assert isinstance(raised.value.__cause__, OSError)
    assert not printer.connected
    assert len(connector.connections) == 1
    assert connector.connections[0].disconnects == 1
    assert sent_job_count(connector) == 0

    printer.print_file(image_path)
    assert len(connector.connections) == 2
    assert sent_job_count(connector) == 1
    printer.close()


def test_printer_not_ready_propagates_and_keeps_the_connection(
    device: PrinterDevice, image_path: str
) -> None:
    connector = FakeConnector()
    connector.next_send_error = PrinterNotReadyError("out of paper", PrinterStatusCode.PAPER_OUT)
    printer = Printer(device, connector)

    with pytest.raises(PrinterNotReadyError):
        printer.print_file(image_path)

    assert printer.connected
    assert connector.connections[0].disconnects == 0
    printer.close()


def test_connect_failure_raises_connection_error(device: PrinterDevice, image_path: str) -> None:
    printer = Printer(device, FakeConnector(connect_error=TimeoutError("no answer")))
    with pytest.raises(PrinterConnectionError) as raised:
        printer.print_file(image_path)
    assert isinstance(raised.value.__cause__, TimeoutError)
    assert not printer.connected


def test_unsupported_extension_is_raised_before_connecting(device: PrinterDevice, tmp_path: Path) -> None:
    connector = FakeConnector()
    printer = Printer(device, connector)

    with pytest.raises(UnsupportedDocumentError):
        printer.print_file(str(tmp_path / "input.docx"))

    assert connector.connections == []


def test_missing_file_keeps_the_connection(device: PrinterDevice, tmp_path: Path) -> None:
    connector = FakeConnector()
    printer = Printer(device, connector)

    with pytest.raises(FileNotFoundError):
        printer.print_file(str(tmp_path / "missing.png"))

    assert printer.connected
    assert sent_job_count(connector) == 0
    printer.close()


def test_unreadable_image_keeps_the_connection(device: PrinterDevice, tmp_path: Path) -> None:
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a png")
    connector = FakeConnector()
    printer = Printer(device, connector)

    with pytest.raises(timiniprint.DocumentReadError):
        printer.print_file(str(broken))

    assert printer.connected
    assert sent_job_count(connector) == 0
    printer.close()


def test_print_text_and_print_image_send_jobs(device: PrinterDevice) -> None:
    connector = FakeConnector()
    with Printer(device, connector) as printer:
        printer.print_text("hello")
        printer.print_image(Image.new("RGB", (40, 20), color=(255, 0, 0)))
    assert sent_job_count(connector) == 2


def test_print_file_works_inside_a_running_event_loop(device: PrinterDevice, image_path: str) -> None:
    connector = FakeConnector()
    printer = Printer(device, connector)

    async def caller() -> None:
        printer.print_file(image_path)

    asyncio.run(caller())
    assert sent_job_count(connector) == 1
    printer.close()


def test_find_printer_returns_first_supported_printer_without_connecting(
    discovery: type, device: PrinterDevice
) -> None:
    discovery.devices = [device]
    printer = find_printer()
    assert printer.name == device.display_name
    assert not printer.connected
    assert discovery.scans == 1


def test_find_printer_raises_when_nothing_is_found(discovery: type) -> None:
    with pytest.raises(PrinterNotFoundError):
        find_printer()


def test_find_printer_raises_when_name_does_not_match(discovery: type, device: PrinterDevice) -> None:
    discovery.devices = [device]
    with pytest.raises(PrinterNotFoundError, match="no-such-printer"):
        find_printer("no-such-printer")


def test_package_exports_the_simple_api() -> None:
    assert timiniprint.find_printer is find_printer
    assert timiniprint.Printer is Printer
    assert timiniprint.PrinterNotReadyError is PrinterNotReadyError
    with pytest.raises(AttributeError):
        timiniprint.no_such_name
