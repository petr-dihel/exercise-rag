"""One image, two roles. The client makes a new connection for each request."""

import json
import os
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

NODE = os.environ["NODE"]
POD = socket.gethostname()
VERSION = os.environ["VERSION"]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"node": NODE, "pod": POD, "version": VERSION}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def observe():
    while True:
        try:
            with urlopen("http://api:8080/", timeout=2) as response:
                api = json.load(response)
            route = "CROSS" if NODE != api["node"] else "LOCAL"
            print(f"{route} {NODE} -> {api['node']} {api['pod']} {api['version']}")
        except (OSError, ValueError, KeyError) as error:
            print(f"ERROR {error}")
        time.sleep(0.5)


if __name__ == "__main__":
    if sys.argv[1] == "client":
        observe()
    elif sys.argv[1] == "api":
        ThreadingHTTPServer(("", 8080), Handler).serve_forever()
    else:
        sys.exit("Expected client or api")
