"""Paged key/value storage and deterministic single-head attention."""

from collections import OrderedDict
from dataclasses import dataclass, field
from math import cos, exp, fsum, sin, sqrt


@dataclass(frozen=True)
class Row:
    token: int
    key: tuple[float, float]
    value: float


def project(token: int, position: int) -> Row:
    phase = token * 0.31 + position * 0.07
    return Row(token, (sin(phase), cos(phase)), sin(token * 1.7))


def predict(rows: list[Row]) -> int:
    """Attend from the final query and quantize the resulting scalar."""
    x, y = rows[-1].key
    weights = [exp((x * r.key[1] - y * r.key[0]) / sqrt(2)) for r in rows]
    context = fsum(w * r.value for w, r in zip(weights, rows)) / fsum(weights)
    return round(100 * (context + 1))


@dataclass
class Page:
    rows: list[Row] = field(default_factory=list)
    users: int = 0
    key: tuple[int, tuple[int, ...]] | None = None
    lineage: int = 0
    ready: int = 0


class Cache:
    """Only immutable full pages are shared. Unpinned pages can be reclaimed."""

    def __init__(self, blocks: int, size: int, reuse: bool):
        self.pages = [Page() for _ in range(blocks)]
        self.size = size
        self.reuse = reuse
        self.free = OrderedDict.fromkeys(range(blocks))
        self.index: dict[tuple[int, tuple[int, ...]], dict[int, None]] = {}
        self.serial = 0

    def release(self, table: list[int]) -> None:
        # Evict suffixes first when their last user leaves.
        for slot in reversed(table):
            page = self.pages[slot]
            page.users -= 1
            if page.users == 0:
                self.free[slot] = None
        table.clear()

    def attach(self, prompt: tuple[int, ...], step: int) -> list[int]:
        """Keep one token to compute logits, even for a fully cached prompt."""
        table = []
        parent = 0
        for end in range(self.size, len(prompt), self.size):
            copies = self.index.get((parent, prompt[end - self.size:end]), {})
            # Prefer an already pinned copy to preserve free space.
            slot = max((i for i in copies if self.pages[i].ready <= step),
                       key=lambda i: self.pages[i].users, default=None)
            if slot is None:
                break
            page = self.pages[slot]
            self.free.pop(slot, None)
            page.users += 1
            table.append(slot)
            parent = page.lineage
        return table

    def _allocate(self) -> int:
        slot, _ = self.free.popitem(last=False)
        old = self.pages[slot]
        if old.key is not None:
            del self.index[old.key][slot]
            if not self.index[old.key]:
                del self.index[old.key]
        self.pages[slot] = Page(users=1)
        return slot

    def _seal(self, table: list[int], step: int) -> None:
        slot = table[-1]
        page = self.pages[slot]
        parent = self.pages[table[-2]].lineage if len(table) > 1 else 0
        page.key = (parent, tuple(row.token for row in page.rows))
        copies = self.index.setdefault(page.key, {})
        if not copies:
            self.serial += 1
            page.lineage = self.serial
        else:
            # Two requests can finish identical blocks in the same step.
            page.lineage = self.pages[next(iter(copies))].lineage
        page.ready = step + 1
        copies[slot] = None

    def write(self, table: list[int], start: int, tokens: tuple[int, ...], step: int) -> None:
        for pos, token in enumerate(tokens, start):
            if pos % self.size == 0:
                table.append(self._allocate())
            page = self.pages[table[-1]]
            assert page.users == 1 and len(page.rows) == pos % self.size
            page.rows.append(project(token, pos))
            if self.reuse and len(page.rows) == self.size:
                self._seal(table, step)

    def sample(self, table: list[int]) -> int:
        return predict([row for slot in table for row in self.pages[slot].rows])
