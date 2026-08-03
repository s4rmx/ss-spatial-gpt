"""Work around Docker/glibc dual-stack DNS failures.

On some hosts, ``socket.getaddrinfo(..., AF_UNSPEC)`` raises
``[Errno -3] Temporary failure in name resolution`` even though AF_INET and
AF_INET6 lookups succeed (or succeed only intermittently). Prefer IPv4 and
retry briefly before failing.
"""

from __future__ import annotations

import socket
import time

_patched = False


def prefer_ipv4_dns() -> None:
    global _patched
    if _patched:
        return
    _orig = socket.getaddrinfo

    def _getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):  # noqa: A002
        last: OSError | None = None
        families = (
            (socket.AF_INET, socket.AF_INET6)
            if family in (0, socket.AF_UNSPEC)
            else (family,)
        )
        for attempt in range(3):
            for fam in families:
                try:
                    return _orig(host, port, fam, type, proto, flags)
                except OSError as exc:
                    last = exc
            time.sleep(0.15 * (attempt + 1))
        assert last is not None
        raise last

    socket.getaddrinfo = _getaddrinfo  # type: ignore[assignment]
    _patched = True


def is_dns_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if "name resolution" in msg or "nameresolution" in msg or "errno -3" in msg:
        return True
    if getattr(exc, "errno", None) == -3:
        return True
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause is not None and cause is not exc:
        return is_dns_error(cause)
    return False
