"""Small, bounded per-process guard for the public educational web routes."""
from collections import OrderedDict
from ipaddress import ip_address
from math import ceil
from threading import Lock
from time import monotonic

from flask import request


class RequestBudget:
    """Fixed window per client; no database, persistent IP log or unbounded map."""

    def __init__(self, limit=120, window=60, capacity=2048, clock=monotonic):
        self.limit, self.window, self.capacity = limit, window, capacity
        self.clock = clock
        self._clients = OrderedDict()
        self._lock = Lock()

    def retry_after(self, client):
        """Return None when accepted, else seconds to retry."""
        with self._lock:
            now = self.clock()
            while self._clients:
                first = next(iter(self._clients))
                if self._clients[first][0] > now:
                    break
                self._clients.popitem(last=False)
            if client not in self._clients:
                if len(self._clients) >= self.capacity:
                    return max(1, ceil(next(iter(self._clients.values()))[0] - now))
                self._clients[client] = (now + self.window, 1)
                return None
            expires, used = self._clients[client]
            if used >= self.limit:
                return max(1, ceil(expires - now))
            self._clients[client] = (expires, used + 1)
            return None


def client_ip(on_vercel=False):
    """Use forwarding information only in the actual Vercel runtime.

    Vercel overwrites X-Forwarded-For at its edge. Direct/local deployments
    deliberately ignore the caller-controlled forwarding header.
    """
    address = request.headers.get("X-Forwarded-For") if on_vercel else None
    for candidate in (address, request.remote_addr):
        if candidate is None:
            continue
        try:
            parsed = ip_address(candidate.strip())
            return str(getattr(parsed, "ipv4_mapped", None) or parsed)
        except ValueError:
            continue
    return "unknown-client"
