from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from urllib.parse import parse_qs, urlparse

from elt_rlvr.sources import SourceBroker


def test_real_http_pagination_extracts_both_pages(monkeypatch):
    requested = []
    records = [{"id": i, "value": i * 2} for i in range(1003)]
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            query = parse_qs(urlparse(self.path).query)
            offset, limit = int(query["offset"][0]), int(query["limit"][0])
            requested.append(offset)
            body = json.dumps(records[offset:offset+limit]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("ELT_API_URL", f"http://127.0.0.1:{server.server_address[1]}")
    try:
        broker = SourceBroker({"api.example": {"kind": "custom_api", "table": "example", "options": {"task": "test"}}})
        frame = broker.extract("api.example")
        assert len(frame) == 1003 and requested == [0, 1000]
        assert frame.iloc[-1]["value"] == 2004
        broker.extract("api.example")
        assert requested == [0, 1000]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
