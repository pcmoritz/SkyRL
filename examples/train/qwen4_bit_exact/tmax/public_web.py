"""Public web egress. The host owns only a listener from the task's private namespace."""

import asyncio
import contextlib
import functools
import ipaddress
import json
import os
import re
import socket
import threading
import urllib.request
from urllib.parse import urlsplit

# IPv4 only. Never resolve task names against the host's DNS or search suffix.
_SPECIAL = tuple(
    map(
        ipaddress.ip_network,
        (
            "0.0.0.0/8",
            "10.0.0.0/8",
            "100.64.0.0/10",
            "127.0.0.0/8",
            "169.254.0.0/16",
            "172.16.0.0/12",
            "192.0.0.0/24",
            "192.0.2.0/24",
            "192.88.99.0/24",
            "192.168.0.0/16",
            "198.18.0.0/15",
            "198.51.100.0/24",
            "203.0.113.0/24",
            "224.0.0.0/4",
            "240.0.0.0/4",
            "168.63.129.16/32",
        ),
    )
)
_PRIVATE = (
    "internal",
    "home.arpa",
    "localhost",
    "local",
    "test",
    "corp",
    "lan",
    "invalid",
    "onion",
    "svc",
    "metadata.google.internal",
    "localdomain",
    "anyscale-staging.com",
    "anyscale.com",
    "in-addr.arpa",
    "ip6.arpa",
)
_PROXY = "http://127.0.0.1:18118"
_BYPASS = "127.0.0.1,localhost,::1,0.0.0.0"
ENV = dict(
    http_proxy=_PROXY, https_proxy=_PROXY, HTTP_PROXY=_PROXY, HTTPS_PROXY=_PROXY, no_proxy=_BYPASS, NO_PROXY=_BYPASS
)
_lock = threading.Lock()
_loop = None
_active = 0


def public(ip):
    address = ipaddress.IPv4Address(ip)
    if not address.is_global or address.is_multicast or address.is_reserved or any(address in net for net in _SPECIAL):
        raise ValueError("non-public")
    return str(address)


def hostname(s):
    s = s.lower().removesuffix(".")
    if re.fullmatch(r"[0-9.]+", s):
        return public(s)
    if (
        len(s) > 253
        or "." not in s
        or not re.fullmatch(r"[a-z]{2,63}", s.rsplit(".", 1)[1])
        or any(s == suffix or s.endswith("." + suffix) for suffix in _PRIVATE)
        or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", p) for p in s.split("."))
    ):
        raise ValueError("not a public DNS name")
    return s


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@functools.lru_cache(maxsize=2048)
def resolve(host, window):
    if host[-1].isdigit():
        return (public(host),)
    # Only the two fixed HTTPS resolvers see DNS requests. No inherited proxy,
    # credential or private resolver. Fail closed, including mixed DNS answers.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    for server in ("https://dns.google/resolve", "https://cloudflare-dns.com/dns-query"):
        req = urllib.request.Request(server + "?type=A&name=" + host, headers={"Accept": "application/dns-json"})
        try:
            with opener.open(req, timeout=5) as r:
                data = json.loads(r.read(65536))
        except (OSError, ValueError):
            continue
        if data.get("Status") != 0:
            continue
        addresses = []
        for record in data.get("Answer", []):
            if record["type"] == 5:
                hostname(record["data"])
            elif record["type"] == 1:
                addresses.append(public(record["data"]))
        if addresses:
            return tuple(addresses)
    raise OSError("public address unavailable")


def parse(header):
    lines = header[:-4].decode("ascii").split("\r\n")
    method, url, version = lines[0].split(" ")
    if version not in ("HTTP/1.1", "HTTP/1.0") or any(ord(c) < 33 or ord(c) > 126 for c in url):
        raise ValueError("invalid request")
    if method == "CONNECT":
        host, port = url.rsplit(":", 1)
        if port != "443":
            raise ValueError("restricted port")
        return hostname(host), 443, None
    if method not in ("GET", "HEAD") or "\\" in url:
        raise ValueError("read only")
    parts = urlsplit(url)
    if (
        parts.scheme != "http"
        or parts.port not in (80, None)
        or not parts.hostname
        or "@" in parts.netloc
        or parts.fragment
    ):
        raise ValueError("invalid HTTP target")
    host = hostname(parts.hostname)
    path = (parts.path or "/") + ("?" + parts.query if parts.query else "")
    request = f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
    return host, 80, request.encode("ascii")


async def dial(host, port):
    loop = asyncio.get_running_loop()
    addresses = await asyncio.to_thread(resolve, host, int(loop.time() // 90))
    for ip in addresses[:3]:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setblocking(False)
        try:
            # Pass a validated numeric address, never resolve the name again.
            await asyncio.wait_for(loop.sock_connect(sock, (public(ip), port)), 5)
            if sock.getpeername()[0] != ip:
                raise ValueError("unexpected peer")
            return await asyncio.open_connection(sock=sock)
        except OSError:
            sock.close()
        except BaseException:
            sock.close()
            raise
    raise OSError("unavailable")


def run_async(coro):
    global _loop
    with _lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, name="public-web", daemon=True).start()
    return asyncio.run_coroutine_threadsafe(coro, _loop).result(12)


def receive(channel):
    channel.settimeout(8)
    msg, fds, _, _ = socket.recv_fds(channel, 1, 1)
    if msg != b"L" or len(fds) != 1:
        raise RuntimeError("sandbox listener unavailable")
    server = socket.socket(fileno=fds[0])
    server.set_inheritable(False)
    if server.getsockname() != ("127.0.0.1", 18118):
        server.close()
        raise RuntimeError("unexpected bind")
    return PublicWeb(server)


class PublicWeb:
    def __init__(self, listener):
        self.tasks = set()
        self.closed = False
        self.requests = 0
        self.remaining = 256 * 1024 * 1024
        self.server = run_async(asyncio.start_server(self.handle, sock=listener, limit=16384))

    async def pipe(self, r, w):
        while self.remaining:
            block = await r.read(min(65536, self.remaining))
            if not block:
                return
            self.remaining = max(0, self.remaining - len(block))
            w.write(block)
            await w.drain()

    async def handle(self, r, w):
        global _active
        if self.closed or len(self.tasks) >= 10 or _active >= 160 or self.requests >= 192 or not self.remaining:
            w.close()
            return
        self.tasks.add(asyncio.current_task())
        _active += 1
        self.requests += 1
        peer = None
        try:
            header = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), 5)
            host, port, request = parse(header)
            async with asyncio.timeout(90):
                reader, peer = await dial(host, port)
                if request is not None:
                    peer.write(request)
                    await peer.drain()
                    await self.pipe(reader, w)
                else:
                    w.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                    await w.drain()
                    streams = [asyncio.create_task(self.pipe(r, peer)), asyncio.create_task(self.pipe(reader, w))]
                    try:
                        await asyncio.wait(streams, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for stream in streams:
                            stream.cancel()
                        await asyncio.gather(*streams, return_exceptions=True)
        except Exception as e:
            if peer is None:
                status = b"403 Forbidden" if isinstance(e, ValueError) else b"502 Bad Gateway"
                with contextlib.suppress(OSError, RuntimeError):
                    w.write(b"HTTP/1.1 " + status + b"\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
                    await w.drain()
        finally:
            w.close()
            if peer is not None:
                peer.close()
            self.tasks.discard(asyncio.current_task())
            _active -= 1

    async def shutdown(self):
        self.closed = True
        self.server.close()
        for task in list(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)
        await self.server.wait_closed()

    def close(self):
        run_async(self.shutdown())
