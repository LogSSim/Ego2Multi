#!/usr/bin/env python3
"""Serve the local comparison gallery with byte ranges for MP4 seeking."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import shutil


class RangeHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        self.bytes_remaining = None
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            return super().send_head()
        size = path.stat().st_size
        range_header = self.headers.get('Range')
        start, end = 0, size - 1
        if range_header:
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', range_header)
            if not match or not any(match.groups()) or size == 0:
                return self.invalid_range(size)
            first, last = match.groups()
            if first:
                start = int(first)
                end = min(int(last), size - 1) if last else size - 1
            else:
                start = max(0, size - int(last))
            if start > end or start >= size:
                return self.invalid_range(size)
        try:
            file = path.open('rb')
        except OSError:
            self.send_error(404)
            return None
        file.seek(start)
        self.bytes_remaining = end - start + 1
        self.send_response(206 if range_header else 200)
        self.send_header('Content-Type', self.guess_type(str(path)))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(self.bytes_remaining))
        if range_header:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        return file

    def invalid_range(self, size):
        self.send_response(416)
        self.send_header('Content-Range', f'bytes */{size}')
        self.send_header('Content-Length', '0')
        self.end_headers()
        return None

    def copyfile(self, source, outputfile):
        try:
            if self.bytes_remaining is None:
                shutil.copyfileobj(source, outputfile)
            else:
                remaining = self.bytes_remaining
                while remaining:
                    chunk = source.read(min(65536, remaining))
                    if not chunk:
                        break
                    outputfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Browsers cancel a fetch when switching clips or seeking.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8877)
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parents[1] / 'new_data/hand_pose_comparison')
    args = parser.parse_args()
    handler = partial(RangeHandler, directory=str(args.directory.resolve()))
    print(f'Hand comparison: http://127.0.0.1:{args.port}/', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), handler).serve_forever()
