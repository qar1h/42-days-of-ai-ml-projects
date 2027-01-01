"""Tests for download.py. A tiny server on this computer stands in for the city's website."""

import _thread
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import download


@pytest.fixture
def parquet_bytes(tmp_path):
    """The contents of a real, very small Parquet file."""
    sample_file = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"fare_amount": [5.8, 12.1, 70.0]}), sample_file)
    return sample_file.read_bytes()


@pytest.fixture
def data_file(tmp_path):
    """Where the download should end up. The data folder does not exist yet."""
    return tmp_path / "data" / "trips.parquet"


@pytest.fixture
def start_server():
    """Return a function that starts a server and gives back its web address.

    `answer` decides what the server does with each request, so every test can
    have a server that behaves well or badly in its own way.
    """
    servers = []

    def start(answer):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                answer(self)

            def log_message(self, *args):
                pass  # Keep the test output quiet.

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/trips.parquet"

    yield start

    for server in servers:
        server.shutdown()
        server.server_close()


def send_headers(request, promised_bytes):
    request.send_response(200)
    request.send_header("Content-Length", str(promised_bytes))
    request.end_headers()


def test_full_download_is_saved(start_server, parquet_bytes, data_file):
    def send_everything(request):
        send_headers(request, len(parquet_bytes))
        request.wfile.write(parquet_bytes)

    exit_code = download.main(start_server(send_everything), data_file)

    assert exit_code == 0
    assert data_file.read_bytes() == parquet_bytes
    assert list(data_file.parent.iterdir()) == [data_file]


FAILED_MESSAGE = (
    "The download did not finish. Nothing was saved. "
    "Check your internet and run it again: uv run download.py\n"
)


def assert_nothing_was_saved(exit_code, data_file, capsys):
    assert exit_code == 1
    assert capsys.readouterr().err == FAILED_MESSAGE
    assert list(data_file.parent.iterdir()) == []


def test_short_download_is_not_saved(start_server, parquet_bytes, data_file, capsys):
    def stop_halfway(request):
        send_headers(request, len(parquet_bytes))
        request.wfile.write(parquet_bytes[: len(parquet_bytes) // 2])

    exit_code = download.main(start_server(stop_halfway), data_file)

    assert_nothing_was_saved(exit_code, data_file, capsys)


def test_failed_connection_gives_the_message(data_file, capsys):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
        # The port is taken but nothing is listening on it, so connecting fails.
        exit_code = download.main(f"http://127.0.0.1:{port}/trips.parquet", data_file)

    assert_nothing_was_saved(exit_code, data_file, capsys)


def test_server_that_hangs_up_gives_the_message(start_server, data_file, capsys):
    def hang_up(request):
        request.close_connection = True

    exit_code = download.main(start_server(hang_up), data_file)

    assert_nothing_was_saved(exit_code, data_file, capsys)


def test_nonsense_reply_gives_the_message(start_server, data_file, capsys):
    def send_nonsense(request):
        request.wfile.write(b"this is not how a web server talks\r\n\r\n")

    exit_code = download.main(start_server(send_nonsense), data_file)

    assert_nothing_was_saved(exit_code, data_file, capsys)


def test_page_that_is_not_parquet_is_not_saved(start_server, data_file, capsys):
    page = b"<html>Please log in to the wifi</html>"

    def send_page(request):
        send_headers(request, len(page))
        request.wfile.write(page)

    exit_code = download.main(start_server(send_page), data_file)

    assert_nothing_was_saved(exit_code, data_file, capsys)


def test_ctrl_c_partway_removes_the_half_file(start_server, parquet_bytes, data_file, capsys):
    half = len(parquet_bytes) // 2

    def press_ctrl_c_halfway(request):
        send_headers(request, len(parquet_bytes))
        request.wfile.write(parquet_bytes[:half])
        _thread.interrupt_main()  # Does to the main program what Ctrl+C does.
        request.wfile.write(parquet_bytes[half:])

    exit_code = download.main(start_server(press_ctrl_c_halfway), data_file)

    assert_nothing_was_saved(exit_code, data_file, capsys)


def test_leftover_part_file_is_replaced(start_server, parquet_bytes, data_file):
    """A .part file can be left behind if the computer itself stops."""
    data_file.parent.mkdir()
    data_file.with_name("trips.parquet.part").write_bytes(b"old half file" * 1000)

    def send_everything(request):
        send_headers(request, len(parquet_bytes))
        request.wfile.write(parquet_bytes)

    exit_code = download.main(start_server(send_everything), data_file)

    assert exit_code == 0
    assert data_file.read_bytes() == parquet_bytes
    assert list(data_file.parent.iterdir()) == [data_file]


def test_good_file_already_there_is_kept(start_server, parquet_bytes, data_file, capsys):
    data_file.parent.mkdir()
    data_file.write_bytes(parquet_bytes)
    requests = []

    exit_code = download.main(start_server(requests.append), data_file)

    assert exit_code == 0
    assert requests == []
    assert data_file.read_bytes() == parquet_bytes
    assert "already here" in capsys.readouterr().out


# A file can be damaged by hand, by a disk problem, or by copying only part of it.
def plain_text(parquet_bytes):
    return b"this is not a table"


def first_half(parquet_bytes):
    return parquet_bytes[: len(parquet_bytes) // 2]


def nothing(parquet_bytes):
    return b""


@pytest.mark.parametrize("damage", [plain_text, first_half, nothing])
def test_damaged_file_is_downloaded_again(
    start_server, parquet_bytes, data_file, capsys, damage
):
    data_file.parent.mkdir()
    data_file.write_bytes(damage(parquet_bytes))

    def send_everything(request):
        send_headers(request, len(parquet_bytes))
        request.wfile.write(parquet_bytes)

    exit_code = download.main(start_server(send_everything), data_file)

    output = capsys.readouterr().out
    assert exit_code == 0
    assert output.startswith(
        "The trip data file can't be read, so it is being downloaded again.\n"
    )
    assert "already here" not in output
    assert data_file.read_bytes() == parquet_bytes
    assert list(data_file.parent.iterdir()) == [data_file]


def test_damaged_file_is_left_alone_if_the_new_download_fails(
    start_server, parquet_bytes, data_file, capsys
):
    data_file.parent.mkdir()
    data_file.write_bytes(b"this is not a table")

    def stop_halfway(request):
        send_headers(request, len(parquet_bytes))
        request.wfile.write(parquet_bytes[: len(parquet_bytes) // 2])

    exit_code = download.main(start_server(stop_halfway), data_file)

    assert exit_code == 1
    assert capsys.readouterr().err == FAILED_MESSAGE
    assert data_file.read_bytes() == b"this is not a table"
    assert list(data_file.parent.iterdir()) == [data_file]
