"""Serve continuous live camera predictions to Unity at http://127.0.0.1:8000."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread
import time


class LiveMessage:
    """Never serve a frozen camera result as a current prediction."""
    def __init__(self):
        self.lock = Lock()
        self.updated = float('-inf')
        self.text = ''

    def publish(self, text):
        with self.lock:
            self.text, self.updated = text, time.monotonic()

    def read(self):
        with self.lock:
            if time.monotonic() - self.updated > 2:
                return 'LIVE CAMERA\nPredicted: UNCERTAIN\nWaiting for camera frames'
            return self.text


def main():
    from live_signar import main as live_camera
    message = LiveMessage()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            content = message.read().encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 8000), Handler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    print('Live prediction server ready on port 8000. Press Play in Unity.')
    try:
        live_camera(on_update=message.publish)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


if __name__ == '__main__':
    main()
