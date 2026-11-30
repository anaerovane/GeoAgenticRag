"""Fast, request-local evidence notes shared by concurrent branches."""
from collections import defaultdict
import re
from threading import Lock


_STOP = set("the a an of to for in on and from is at by with this that".split())


def _terms(text):
    return set(re.findall(r"[\w-]{2,}", text.casefold())) - _STOP


class QueryMemory:
    def __init__(self):
        self._lock = Lock()
        self._notes = []
        self._index = defaultdict(set)

    def write(self, node_id, summary, evidence_call_id):
        terms = _terms(summary)
        with self._lock:
            index = len(self._notes)
            note = {"memory_id": f"m{index + 1}", "node_id": node_id,
                    "summary": summary, "evidence_call_id": evidence_call_id}
            self._notes.append(note)
            for term in terms:
                self._index[term].add(index)
            return dict(note)

    def recall(self, task, node_id, seen, limit=3):
        terms = _terms(task)
        with self._lock:
            hits = defaultdict(int)
            for term in terms:
                for index in self._index.get(term, ()):
                    if index not in seen and self._notes[index]["node_id"] != node_id:
                        hits[index] += 1
            ranked = sorted(hits, key=lambda index: (hits[index], index), reverse=True)[:limit]
            seen.update(ranked)
            return [dict(self._notes[index]) for index in ranked]

    def snapshot(self):
        with self._lock:
            return [dict(note) for note in self._notes]
