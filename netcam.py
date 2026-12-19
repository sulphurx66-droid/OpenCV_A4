"""Network camera support: resolve an HTTP camera address and read frames.

The workbench normally uses a local camera. This module adds a network source
such as a phone camera app (IP Webcam) at ``http://10.221.244.107:8080``.

Resolution order:
1. RTSP / RTMP addresses go straight to OpenCV FFmpeg.
2. An HTTP address that already serves a video stream or JPEG is used directly.
3. An HTML page is scanned for media links and common stream/snapshot paths
   (``/video``, ``/mjpeg``, ``/shot.jpg``, ``/?action=stream`` ...).
4. Streams OpenCV can decode are opened with the FFmpeg backend. Otherwise the
   first working JPEG snapshot URL is polled in a background thread, which also
   covers cameras that only offer single-frame JPEG endpoints.

The returned camera object exposes the small part of the cv.VideoCapture
interface used by the workbench: read(), get(), set(), release(), isOpened().
"""
from __future__ import annotations

import base64
import re
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit
from urllib.request import (HTTPDefaultErrorHandler, HTTPErrorProcessor, HTTPHandler,
                            HTTPRedirectHandler, HTTPSHandler, OpenerDirector, ProxyHandler,
                            Request)

import cv2 as cv
import numpy as np

DEFAULT_URL = 'http://10.221.244.107:8080'
PROBE_TIMEOUT = 2.5
STREAM_TIMEOUT_MS = 4000
SNAPSHOT_TIMEOUT = 4.0
READ_TIMEOUT = 1.5
STALE_AFTER = 3.0
MAX_JPEG_BYTES = 4 * 1024 * 1024
SCHEMES = ('http', 'https', 'rtsp', 'rtmp')

# Preferred first. Used only when the given address is not already a stream.
COMMON_PATHS = ('video', 'videofeed', 'mjpeg', 'stream', 'mjpegstream',
                '?action=stream', 'shot.jpg', 'image/jpg', 'photo.jpg',
                '?action=snapshot', 'capture', 'snapshot.jpg')
STREAM_WORDS = ('video', 'mjpeg', 'mjpg', 'stream', 'feed')


def normalize(url):
    """Return a usable URL or raise ValueError with a readable hint."""
    url = (url or '').strip()
    if not url:
        raise ValueError(f'请先填写网络摄像头地址，例如 {DEFAULT_URL}。')
    if not re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', url):
        url = 'http://' + url
    try:
        parts = urlsplit(url)
        _ = parts.port
    except ValueError as exc:
        raise ValueError('网络摄像头地址格式不正确，请检查主机和端口。') from exc
    if parts.scheme.lower() not in SCHEMES:
        raise ValueError('网络摄像头地址需以 http://、https://、rtsp:// 或 rtmp:// 开头。')
    if not parts.hostname:
        raise ValueError(f'网络摄像头地址不完整，例如 {DEFAULT_URL}。')
    return url


def mask_url(url):
    """Hide a password embedded in the address before showing it in the UI."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if parts.password is None:
        return url
    host = parts.hostname or ''
    if ':' in host:
        host = f'[{host}]'
    user = parts.username or ''
    netloc = f'{user}:***@{host}' + (f':{parts.port}' if parts.port else '')
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _clean_url(url):
    """URL without user info, which is sent separately as an Authorization header."""
    parts = urlsplit(url)
    host = parts.hostname or ''
    if ':' in host:
        host = f'[{host}]'
    netloc = host + (f':{parts.port}' if parts.port else '')
    return urlunsplit((parts.scheme.lower(), netloc, parts.path or '/', parts.query, parts.fragment))


def _request(url):
    headers = {'User-Agent': 'Mozilla/5.0 SulphurWorkbench/1.0', 'Accept': '*/*'}
    parts = urlsplit(url)
    if parts.username is not None:
        token = f'{unquote(parts.username)}:{unquote(parts.password or "")}'.encode('utf-8')
        headers['Authorization'] = 'Basic ' + base64.b64encode(token).decode('ascii')
    return Request(_clean_url(url), headers=headers)


def _origin(url):
    parts = urlsplit(url)
    host = parts.hostname or ''
    if ':' in host:
        host = f'[{host}]'
    netloc = host + (f':{parts.port}' if parts.port else '')
    return f'{parts.scheme.lower()}://{netloc}/'


def _network_error(url, exc):
    reason = getattr(exc, 'reason', exc)
    text = str(reason)
    code = getattr(reason, 'errno', None) or getattr(exc, 'errno', None)
    shown = mask_url(url)
    if isinstance(reason, ConnectionRefusedError) or code in (10061, 111, 61):
        return (f'无法连接网络摄像头 {shown}：目标拒绝连接。'
                '请确认相机已开启、与电脑处于同一网络，且地址和端口正确。')
    if isinstance(reason, TimeoutError) or 'timed out' in text.lower() or code in (10060, 110):
        return (f'连接网络摄像头 {shown} 超时。请检查网络、地址和端口，'
                '或确认相机没有休眠、仍停留在取景界面。')
    if 'getaddrinfo' in text.lower() or 'name or service' in text.lower():
        return f'无法解析网络摄像头地址 {shown}，请检查主机名或 IP。'
    return f'无法连接网络摄像头 {shown}：{text}'


def make_opener(url):
    """HTTP opener without the HTTPS handler unless the address needs it.

    LAN cameras speak plain HTTP; skipping HTTPSHandler avoids creating a TLS
    context (and its certificate files) until an https:// address asks for it.
    System proxies are ignored so local camera addresses are always direct.
    """
    opener = OpenerDirector()
    handlers = [ProxyHandler({}), HTTPDefaultErrorHandler(), HTTPRedirectHandler(),
                HTTPErrorProcessor(), HTTPHandler()]
    if urlsplit(url).scheme.lower() == 'https':
        handlers.append(HTTPSHandler())
    for handler in handlers:
        opener.add_handler(handler)
    return opener


def probe(url, timeout=PROBE_TIMEOUT):
    """Fetch only the headers (plus a small body prefix for pages/media)."""
    opener = make_opener(url)
    try:
        with opener.open(_request(url), timeout=timeout) as resp:
            raw_type = (resp.headers.get('Content-Type', '') or '').lower()
            ctype = (resp.headers.get_content_type() or '').lower()
            status = getattr(resp, 'status', 200)
            body = b''
            if not ctype or ctype in ('text/html', 'application/xhtml+xml', 'text/plain'):
                body = resp.read(65536)
            elif ctype.startswith('image/') or 'multipart' in raw_type or ctype == 'application/octet-stream':
                try:
                    body = resp.read(1024)
                except OSError:
                    body = b''
            return {'url': url, 'status': status, 'content_type': ctype,
                    'raw_type': raw_type, 'body': body}
    except HTTPError as exc:
        return {'url': url, 'status': exc.code, 'error': f'HTTP {exc.code}',
                'content_type': '', 'raw_type': '', 'body': b''}
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        return {'url': url, 'error': _network_error(url, exc), 'fatal': True,
                'content_type': '', 'raw_type': '', 'body': b''}
    except Exception as exc:  # one odd candidate must not abort the whole scan
        return {'url': url, 'error': f'探测失败：{exc}', 'fatal': False,
                'content_type': '', 'raw_type': '', 'body': b''}


def _classify(info, url=''):
    ctype = info.get('content_type', '')
    raw_type = info.get('raw_type', '')
    if 'multipart/x-mixed-replace' in raw_type or 'multipart/x-mixed-replace' in ctype:
        return 'stream'
    if ctype.startswith('video/'):
        return 'stream'
    if ctype.startswith('image/'):
        return 'snapshot'
    if ctype in ('text/html', 'application/xhtml+xml'):
        return 'page'
    if ctype == 'application/octet-stream' or not ctype:
        low = url.lower()
        if any(word in low for word in STREAM_WORDS) or 'mjpg' in low:
            return 'stream'
    if ctype == 'text/plain' and b'<html' in info.get('body', b'')[:400].lower():
        return 'page'
    return 'unknown'


def _page_links(page_url, body):
    text = body.decode('utf-8', 'ignore')
    links = []
    for match in re.finditer(r'''(?:src|href|data-src|data-url)\s*=\s*["']([^"']+)["']''', text, re.I):
        raw = match.group(1).strip()
        if not raw or raw.lower().startswith(('javascript:', 'data:', '#', 'mailto:')):
            continue
        full = urljoin(page_url, raw)
        if _origin(full) != _origin(page_url):
            continue  # ignore links to other sites such as manuals or app stores
        low = full.lower()
        if any(word in low for word in ('video', 'mjpeg', 'mjpg', 'stream', 'shot', '.jpg',
                                        '.jpeg', 'image', 'cam', 'snap', 'capture', 'feed')):
            links.append(full)
    for match in re.finditer(r'''["']((?:https?://[^"'<> ]+)?/(?:video|mjpeg|stream|videofeed|shot\.jpg|mjpg)[^"'<> ]*)["']''', text, re.I):
        links.append(urljoin(page_url, match.group(1)))
    return links


def _dedupe(items):
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def resolve(url, timeout=PROBE_TIMEOUT):
    """Return verified candidates as a list of (kind, url), best first."""
    url = normalize(url)
    if urlsplit(url).scheme.lower() in ('rtsp', 'rtmp'):
        return [('stream', url)]
    first = probe(url, timeout)
    if first.get('fatal'):
        raise ValueError(first['error'])
    status = first.get('status', 0)
    if first.get('error'):
        if status in (401, 403):
            raise ValueError(f'网络摄像头要求登录（HTTP {status}）。'
                             '可将用户名和密码写入地址，例如 http://用户名:密码@主机:端口。')
        kind = 'unknown'
    else:
        kind = _classify(first, url)
        if kind == 'stream':
            return [('stream', url)]
        if kind == 'snapshot':
            return [('snapshot', url)]

    origin = _origin(url)
    candidates = []
    if kind == 'page':
        candidates.extend(_page_links(url, first.get('body', b'')))
    candidates.extend(urljoin(origin, path) for path in COMMON_PATHS)
    if kind == 'unknown' and status not in (404, 405):
        # An unknown response at the given address may still be a stream.
        candidates.insert(0, url)
    candidates = [c for c in _dedupe(candidates) if c != url and c.startswith(('http://', 'https://'))]

    streams = []
    snapshots = []
    for cand in candidates:
        info = probe(cand, min(timeout, 1.8))
        if info.get('fatal') or info.get('error'):
            continue
        found = _classify(info, cand)
        if found == 'stream':
            streams.append(cand)
        elif found == 'snapshot':
            snapshots.append(cand)
    result = [('stream', c) for c in _dedupe(streams)] + [('snapshot', c) for c in _dedupe(snapshots)]
    if not result:
        shown = mask_url(url)
        raise ValueError(f'已连接 {shown}，但未找到可用的视频流。'
                         f'请确认相机已开启网络/视频模式，或直接填写视频流地址，'
                         f'例如 {_origin(url)}video 或 {_origin(url)}shot.jpg。')
    return result


class StreamCamera:
    """OpenCV FFmpeg stream with the same small interface as cv.VideoCapture."""
    mode = 'stream'

    def __init__(self, cap, url, requested_url=None, first_frame=None):
        self._cap = cap
        self.resolved_url = url
        self.requested_url = requested_url or url
        self._first = first_frame
        self._lock = threading.Lock()

    def isOpened(self):
        return self._cap.isOpened()

    def read(self):
        with self._lock:
            if self._first is not None:
                frame, self._first = self._first, None
                return True, frame
            return self._cap.read()

    def get(self, prop):
        if prop in (cv.CAP_PROP_EXPOSURE, cv.CAP_PROP_AUTO_EXPOSURE):
            return -1.0
        try:
            return self._cap.get(prop)
        except cv.error:
            return 0.0

    def set(self, prop, value):
        if prop in (cv.CAP_PROP_EXPOSURE, cv.CAP_PROP_AUTO_EXPOSURE):
            return False
        try:
            return bool(self._cap.set(prop, value))
        except cv.error:
            return False

    def release(self):
        self._cap.release()


def _open_stream(url, open_timeout=STREAM_TIMEOUT_MS):
    cap = None
    params = [cv.CAP_PROP_OPEN_TIMEOUT_MSEC, open_timeout,
              cv.CAP_PROP_READ_TIMEOUT_MSEC, open_timeout]
    try:
        cap = cv.VideoCapture(url, cv.CAP_FFMPEG, params)
    except (cv.error, TypeError):
        try:
            cap = cv.VideoCapture(url, cv.CAP_FFMPEG)
        except cv.error:
            cap = None
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        return None
    try:
        ok, frame = cap.read()
    except cv.error:
        ok, frame = False, None
    if not ok or frame is None:
        cap.release()
        return None
    return StreamCamera(cap, url, first_frame=frame)


def fetch_jpeg(url, opener=None, timeout=SNAPSHOT_TIMEOUT):
    """Read one JPEG from a snapshot endpoint or the first part of a stream."""
    opener = opener or make_opener(url)
    with opener.open(_request(url), timeout=timeout) as resp:
        raw_type = (resp.headers.get('Content-Type', '') or '').lower()
        if 'text/html' in raw_type:
            raise ValueError('该地址返回的是网页而不是图片')
        buf = bytearray()
        while len(buf) < MAX_JPEG_BYTES:
            chunk = resp.read(16384)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                start = buf.find(b'\xff\xd8')
                if start < 0:
                    if len(buf) > 1:
                        del buf[:-1]
                    break
                end = buf.find(b'\xff\xd9', start + 2)
                if end < 0:
                    if start:
                        del buf[:start]
                    break
                data = np.frombuffer(bytes(buf[start:end + 2]), np.uint8)
                frame = cv.imdecode(data, cv.IMREAD_COLOR)
                del buf[:end + 2]
                if frame is not None:
                    return frame
    raise ValueError('未从该地址解析到 JPEG 画面')


class SnapshotCamera:
    """Poll a JPEG endpoint in a background thread for cameras without MJPEG."""
    mode = 'snapshot'

    def __init__(self, url, fps=15.0, requested_url=None):
        self.resolved_url = url
        self.requested_url = requested_url or url
        self.fps = float(fps)
        self._opener = make_opener(url)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame = None
        self._stamp = 0.0
        self._seq = 0
        self._read_seq = 0
        self._error = None
        try:
            first = fetch_jpeg(url, self._opener)
        except Exception as exc:
            raise ValueError(f'无法从网络摄像头读取画面（{mask_url(url)}）。'
                             '请确认该地址提供的是视频流或 JPEG 快照。') from exc
        self._frame = first
        self._stamp = time.monotonic()
        self._seq = 1
        self._thread = threading.Thread(target=self._loop, name='snapshot-camera', daemon=True)
        self._thread.start()

    def _loop(self):
        interval = 1.0 / max(self.fps, 1.0)
        while not self._stop.is_set():
            began = time.monotonic()
            try:
                frame = fetch_jpeg(self.resolved_url, self._opener)
                with self._lock:
                    self._frame = frame
                    self._stamp = time.monotonic()
                    self._seq += 1
                    self._error = None
            except Exception as exc:  # keep retrying; read() reports a stale stream
                with self._lock:
                    self._error = exc
            self._stop.wait(max(0.0, interval - (time.monotonic() - began)))

    def isOpened(self):
        return not self._stop.is_set() and self._thread.is_alive()

    def read(self):
        deadline = time.monotonic() + READ_TIMEOUT
        while True:
            with self._lock:
                if time.monotonic() - self._stamp > STALE_AFTER:
                    return False, None
                if self._seq > self._read_seq:
                    self._read_seq = self._seq
                    return True, self._frame
            now = time.monotonic()
            if now >= deadline:
                # Never count a cached snapshot as another feedback sample.
                return False, None
            time.sleep(0.01)

    def get(self, prop):
        if prop == cv.CAP_PROP_EXPOSURE:
            return -1.0
        if prop == cv.CAP_PROP_FPS:
            return self.fps
        with self._lock:
            frame = self._frame
        if frame is not None:
            if prop == cv.CAP_PROP_FRAME_WIDTH:
                return float(frame.shape[1])
            if prop == cv.CAP_PROP_FRAME_HEIGHT:
                return float(frame.shape[0])
        return 0.0

    def set(self, prop, value):
        return False

    def release(self):
        self._stop.set()
        thread = getattr(self, '_thread', None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)


def open_network_camera(url):
    """Open a network camera address; raise ValueError with a readable reason."""
    url = normalize(url)
    candidates = resolve(url)
    shown = mask_url(url)
    for kind, target in candidates:
        if kind == 'stream':
            cam = _open_stream(target)
            if cam is not None:
                cam.requested_url = url
                return cam
    for kind, target in candidates:
        if kind == 'snapshot':
            try:
                return SnapshotCamera(target, requested_url=url)
            except ValueError:
                continue
    raise ValueError(f'已找到网络摄像头 {shown} 的媒体地址，但无法解码画面。'
                     '请确认相机画面正常、没有被其他程序占用，或换用 /shot.jpg 快照地址。')
