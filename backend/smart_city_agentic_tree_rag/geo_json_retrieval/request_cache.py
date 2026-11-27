"""Bounded single-flight memo shared only by branches of one query request."""
from concurrent.futures import Future
from threading import Lock


class RequestMemo:
    def __init__(self, max_entries=128):
        self.max_entries = max_entries
        self._lock = Lock()
        self._entries = {}

    def compute(self, key, factory, retain=lambda result: True):
        with self._lock:
            future = self._entries.get(key)
            owner = future is None
            if owner:
                if len(self._entries) >= self.max_entries:
                    future = None
                else:
                    future = Future()
                    self._entries[key] = future
        if future is None:
            return factory(), False
        if not owner:
            return future.result(), True
        try:
            result = factory()
            future.set_result(result)
            if not retain(result):
                with self._lock:
                    if self._entries.get(key) is future:
                        self._entries.pop(key)
            return result, False
        except BaseException as exc:
            future.set_exception(exc)
            with self._lock:
                if self._entries.get(key) is future:
                    self._entries.pop(key)
            raise

