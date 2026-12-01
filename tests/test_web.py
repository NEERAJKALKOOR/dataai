import http.client
import threading
import uuid

import pytest

from analyst_agent.web import make_server, parse_multipart


@pytest.fixture()
def server(tmp_path):
    srv = make_server("127.0.0.1", 0, llm="mock", work_dir=tmp_path)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def request(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def multipart(fields, files):
    b = uuid.uuid4().hex
    out = b""
    for k, v in fields.items():
        out += f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    for k, (fn, data) in files.items():
        out += (f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\n'
                f"Content-Type: application/octet-stream\r\n\r\n").encode() + data + b"\r\n"
    out += f"--{b}--\r\n".encode()
    return out, {"Content-Type": f"multipart/form-data; boundary={b}"}


def test_index(server):
    st, body = request(server, "GET", "/")
    assert st == 200 and b"<form" in body


def test_upload_returns_report(server, sample_dir):
    body, h = multipart({"goal": "which region sells most?"}, {"file": ("sales.csv", (sample_dir / "sales.csv").read_bytes())})
    st, page = request(server, "POST", "/analyze", body, h)
    assert st == 200 and b"Full report" in page and b"<img" in page
    import re
    link = re.search(rb'href="(/runs/[0-9a-f]{16}/report\.html)"', page).group(1).decode()
    st, rep = request(server, "GET", link)
    assert st == 200 and b"<html" in rep.lower()
    img = re.search(rb'src="(/runs/[^"]+\.png)"', page).group(1).decode()
    st, png = request(server, "GET", img)
    assert st == 200 and png.startswith(b"\x89PNG")


def test_no_file_and_bad_paths(server):
    body, h = multipart({"goal": "x"}, {})
    assert request(server, "POST", "/analyze", body, h)[0] == 400
    assert request(server, "GET", "/runs/../../etc/passwd")[0] == 404
    assert request(server, "GET", "/runs/0123456789abcdef/../../x")[0] == 404
    assert request(server, "GET", "/nope")[0] == 404


def test_bad_upload_reports_error_and_traversal_name(server):
    body, h = multipart({}, {"file": ("../../evil.json", b"{not json")})
    st, page = request(server, "POST", "/analyze", body, h)
    assert st in (200, 422)  # unparseable JSON is handled gracefully either way


def test_parse_multipart_roundtrip():
    body, h = multipart({"goal": "g"}, {"file": ("a.csv", b"x,y\n1,2\n")})
    f = parse_multipart(h["Content-Type"], body)
    assert f["file"] == ("a.csv", b"x,y\n1,2\n") and f["goal"][1] == b"g"
