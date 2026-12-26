"""Per-episode local IPC. The default Box still uses the original one-shot jail."""

import socket
import public_web
import math
import os
import selectors
import struct
import subprocess
import time


class PrivateSession:
    def __init__(self, binary, root, cwd, env, *, public=False):
        self.proxy = None
        control, child = socket.socketpair()
        with control, child:
            cmd = ["/usr/bin/unshare", "-Urnifp", "--kill-child", str(binary), str(root), cwd, "--local-session"]
            if public:
                cmd.append(str(child.fileno()))
                env = dict(env, **public_web.ENV)
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
                close_fds=True,
                bufsize=0,
                pass_fds=(child.fileno(),) if public else (),
            )
            child.close()
            if public:
                try:
                    self.proxy = public_web.receive(control)
                except BaseException:
                    self.close()
                    raise
        os.set_blocking(self.proc.stdin.fileno(), False)
        os.set_blocking(self.proc.stdout.fileno(), False)

    def _transfer(self, data, end, write=False):
        stream = self.proc.stdin if write else self.proc.stdout
        view = memoryview(data)
        with selectors.DefaultSelector() as selector:
            selector.register(stream, selectors.EVENT_WRITE if write else selectors.EVENT_READ)
            while view:
                remaining = end - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("Sandbox supervisor failed its deadline")
                try:
                    n = stream.write(view) if write else stream.readinto(view)
                except BlockingIOError:
                    continue
                if n is None:
                    continue
                if not n:
                    raise RuntimeError("Sandbox supervisor exited")
                view = view[n:]
        return data

    def call(self, command, *args, stdin=b"", timeout=120, check=False, propagate_timeout=False):
        if len(args) > 1 or not 0 < timeout <= 600:
            raise ValueError("Unexpected sandbox arguments")
        cmd = command.encode()
        arg = args[0].encode() if args else b""
        if max(len(cmd), len(arg)) > 131071 or len(stdin) > 64 * 1024 * 1024:
            raise ValueError("Sandbox input too large")
        header = struct.pack("<5I", len(cmd), len(arg), len(args), len(stdin), math.ceil(1000 * timeout))
        end = time.monotonic() + timeout + 5
        self._transfer(header + cmd + arg, end, True)
        if stdin:
            self._transfer(stdin, end, True)
        rc, size, expired = struct.unpack("<3i", self._transfer(bytearray(12), end))
        if not 0 <= size <= 16384:
            raise RuntimeError("Unexpected sandbox output length")
        output = self._transfer(bytearray(size), end).decode(errors="replace").rstrip()
        if expired:
            if propagate_timeout:
                raise subprocess.TimeoutExpired("sandbox command", timeout)
            return 124, "Time limit exceeded"
        if check and rc:
            raise RuntimeError((rc, output[:500]))
        return rc, output

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        finally:
            self.proc.stdout.close()
            if self.proxy is not None:
                self.proxy.close()
