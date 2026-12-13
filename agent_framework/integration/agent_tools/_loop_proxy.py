"""Byte relay for the controller's direct stdio child. No API config or grants."""

import os
import select
import socket
import sys


def relay(path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.connect(path)
        while True:
            ready, _, _ = select.select([0, channel], [], [])
            if channel in ready:
                chunk = channel.recv(65536)
                if not chunk:
                    return
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            if 0 in ready:
                chunk = os.read(0, 65536)
                if not chunk:
                    return
                channel.sendall(chunk)


if __name__ == "__main__":
    try:
        relay(sys.argv[1])
    except Exception:
        raise SystemExit(2)
