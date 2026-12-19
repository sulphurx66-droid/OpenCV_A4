"""Offline tests for the network camera module using a local fake HTTP camera."""
import base64
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import cv2 as cv
import numpy as np

import netcam


def jpeg(color, size=(128, 72)):
    img = np.zeros((size[1], size[0], 3), np.uint8)
    img[:] = color
    ok, data = cv.imencode('.jpg', img)
    assert ok
    return data.tobytes()


GREEN = (0, 200, 0)
BLUE = (220, 60, 0)


class CameraHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, ctype, body, length=None):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body) if length is None else length))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        mode = self.server.mode
        parts = urlsplit(self.path)
        path, query = parts.path, parts.query
        if path == '/auth':
            if not self.headers.get('Authorization'):
                self.send_response(401)
                self.send_header('WWW-Authenticate', 'Basic realm="cam"')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            self._send(200, 'image/jpeg', jpeg(BLUE))
            return
        if path == '/':
            if mode == 'full':
                page = b'<html><body><img id="stream" src="/shot.jpg"><p>camera</p></body></html>'
                self._send(200, 'text/html; charset=utf-8', page)
            elif mode in ('bare', 'broken_stream'):
                self._send(200, 'text/html; charset=utf-8', b'<html><body>hello</body></html>')
            else:
                self._send(404, 'text/plain', b'not found')
            return
        if path == '/video' and mode in ('full', 'stream_only', 'broken_stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            try:
                if mode == 'broken_stream':
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\nnot-a-jpeg\r\n')
                    self.wfile.flush()
                    return
                for i in range(40):
                    data = jpeg(GREEN if i % 2 == 0 else BLUE)
                    head = (b'--frame\r\nContent-Type: image/jpeg\r\n'
                            + f'Content-Length: {len(data)}\r\n\r\n'.encode())
                    self.wfile.write(head + data + b'\r\n')
                    self.wfile.flush()
                    time.sleep(0.02)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass
            return
        if path == '/shot.jpg' and mode in ('full', 'snapshot_only', 'broken_stream'):
            self._send(200, 'image/jpeg', jpeg(BLUE))
            return
        self._send(404, 'text/plain', b'not found')


class Server:
    def __init__(self, mode):
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), CameraHandler)
        self.httpd.daemon_threads = True
        self.httpd.mode = mode
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self):
        return f'http://127.0.0.1:{self.httpd.server_address[1]}'

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


def unused_port():
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class NetworkCameraTest(unittest.TestCase):
    def test_normalize_and_mask(self):
        self.assertEqual(netcam.normalize(' 172.19.0.1:8080 '), 'http://172.19.0.1:8080')
        self.assertEqual(netcam.normalize('http://172.19.0.1:8080'), 'http://172.19.0.1:8080')
        self.assertEqual(netcam.normalize('rtsp://172.19.0.1:8554/live'), 'rtsp://172.19.0.1:8554/live')
        for bad in ('', '   ', 'ftp://172.19.0.1:8080', 'http://', 'http://172.19.0.1:abc'):
            with self.assertRaises(ValueError):
                netcam.normalize(bad)
        self.assertEqual(netcam.mask_url('http://admin:secret@172.19.0.1:8080/video'),
                         'http://admin:***@172.19.0.1:8080/video')
        self.assertEqual(netcam.mask_url('http://172.19.0.1:8080'), 'http://172.19.0.1:8080')

    def test_resolve_prefers_stream(self):
        with Server('full') as server:
            url = server.url
            self.assertEqual(netcam.normalize(url), url)
            kinds = netcam.resolve(url)
            self.assertEqual(kinds[0], ('stream', url + '/video'))
            self.assertIn(('snapshot', url + '/shot.jpg'), kinds)
            self.assertTrue(all(k == 'stream' for k, _ in kinds[:kinds.index(('snapshot', url + '/shot.jpg'))]))

    def test_open_mjpeg_stream(self):
        with Server('full') as server:
            cam = netcam.open_network_camera(server.url)
            try:
                self.assertEqual(cam.mode, 'stream')
                self.assertEqual(cam.requested_url, server.url)
                self.assertTrue(cam.isOpened())
                ok, frame = cam.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (72, 128, 3))
                self.assertEqual(cam.get(cv.CAP_PROP_EXPOSURE), -1.0)
                self.assertFalse(cam.set(cv.CAP_PROP_EXPOSURE, -5))
                self.assertFalse(cam.set(cv.CAP_PROP_AUTO_EXPOSURE, 1))
                ok, frame = cam.read()
                self.assertTrue(ok)
            finally:
                cam.release()

    def test_open_snapshot_only(self):
        with Server('snapshot_only') as server:
            cam = netcam.open_network_camera(server.url + '/shot.jpg')
            try:
                self.assertEqual(cam.mode, 'snapshot')
                self.assertTrue(cam.isOpened())
                for _ in range(3):
                    ok, frame = cam.read()
                    self.assertTrue(ok)
                    self.assertEqual(frame.shape, (72, 128, 3))
                    np.testing.assert_allclose(frame.mean(axis=(0, 1)), BLUE, atol=25)
                self.assertAlmostEqual(cam.get(cv.CAP_PROP_FRAME_WIDTH), 128)
                self.assertAlmostEqual(cam.get(cv.CAP_PROP_FRAME_HEIGHT), 72)
                self.assertEqual(cam.get(cv.CAP_PROP_EXPOSURE), -1)
                self.assertFalse(cam.set(cv.CAP_PROP_AUTO_EXPOSURE, 1))
            finally:
                cam.release()
                self.assertFalse(cam.isOpened())

    def test_snapshot_falls_back_when_stream_unreadable(self):
        with Server('broken_stream') as server:
            cam = netcam.open_network_camera(server.url)
            try:
                self.assertEqual(cam.mode, 'snapshot')
                ok, frame = cam.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (72, 128, 3))
            finally:
                cam.release()

    def test_jpeg_from_multipart_prefix(self):
        with Server('stream_only') as server:
            frame = netcam.fetch_jpeg(server.url + '/video', timeout=3)
            self.assertEqual(frame.shape[:2], (72, 128))
            np.testing.assert_allclose(frame.mean(axis=(0, 1)), GREEN, atol=25)

    def test_auth_and_errors(self):
        with Server('bare') as server:
            with self.assertRaises(ValueError) as ctx:
                netcam.resolve(server.url)
            self.assertIn('未找到可用的视频流', str(ctx.exception))
        with Server('full') as server:
            host = server.url.split('//')[1]
            with self.assertRaises(ValueError) as ctx:
                netcam.resolve(f'http://{host}/auth')
            self.assertIn('HTTP 401', str(ctx.exception))
            cam = netcam.open_network_camera(f'http://user:pass@{host}/auth')
            try:
                self.assertEqual(cam.mode, 'snapshot')
                ok, frame = cam.read()
                self.assertTrue(ok)
            finally:
                cam.release()
        url = f'http://127.0.0.1:{unused_port()}/'
        with self.assertRaises(ValueError) as ctx:
            netcam.resolve(url)
        self.assertIn('无法连接网络摄像头', str(ctx.exception))
        self.assertIn('拒绝连接', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
