"""Trace an FCFS queue with decode priority, chunking and recomputation."""

from dataclasses import dataclass, field
from itertools import pairwise

from cache import Cache


@dataclass(frozen=True)
class Request:
    name: str
    prompt: tuple[int, ...]
    limit: int
    arrival: int = 1


@dataclass(eq=False)
class Job:
    request: Request
    rank: int
    table: list[int] = field(default_factory=list)
    output: list[int] = field(default_factory=list)
    emitted: list[int] = field(default_factory=list)
    computed: int = 0
    high_water: int = 0

    @property
    def context(self):
        return self.request.prompt + tuple(self.output)

    @property
    def phase(self):
        if self.computed < self.high_water:
            return "rebuild"
        return "decode" if self.output else "prefill"


def run(requests, *, blocks=12, size=4, budget=16, slots=3, reuse=True, fixed=False):
    """All times are one-based step numbers. Fixed cohorts have an admission barrier."""
    if any(type(n) is not int or n < 1 for n in (blocks, size, budget, slots)):
        raise ValueError("blocks, size, budget and slots must be positive integers")
    requests = sorted(requests, key=lambda req: req.arrival)
    if not requests or len({r.name for r in requests}) != len(requests):
        raise ValueError("provide one or more requests with distinct names")
    for req in requests:
        if not req.prompt or req.limit < 1 or req.arrival < 1:
            raise ValueError("each request needs a prompt, positive limit and arrival")
        if len(req.prompt) + req.limit - 1 > blocks * size:
            raise ValueError(f"{req.name} cannot fit even when served alone")

    jobs = [Job(req, i) for i, req in enumerate(requests)]
    cache = Cache(blocks, size, reuse)
    waiting, active, trace = jobs.copy(), [], []
    step = hits = rebuilt = pauses = peak = 0
    while waiting or active:
        step += 1
        if not active:
            step = max(step, waiting[0].request.arrival)
        left = budget
        events, worked, paused = [], set(), set()
        # Active decodes each need exactly one token. New work comes last.
        ready = sorted(active, key=lambda job: (job.phase != "decode", job.rank))
        for job in ready + waiting.copy():
            if not left or job in paused:
                continue
            req = job.request
            new = job not in active
            if new:
                if paused or req.arrival > step or len(active) == slots:
                    break
                if fixed and active and job.rank // slots != active[0].rank // slots:
                    break
                job.table = cache.attach(req.prompt, step)
                job.computed = len(job.table) * size
            start = job.computed
            # Partial private pages have room even if the free queue is empty.
            def room():
                return (len(job.table) + len(cache.free)) * size - start

            while not room() and not new:
                victims = [j for j in active if j.rank > job.rank and j not in worked]
                if not victims:
                    break
                victim = max(victims, key=lambda j: j.rank)
                active.remove(victim)
                cache.release(victim.table)
                victim.computed = 0
                paused.add(victim)
                pauses += 1
                events.append(dict(name=victim.request.name, phase="pause", tokens=0))
            if not room():
                if new:
                    cache.release(job.table)
                    job.computed = 0
                    break
                continue

            if new:
                waiting.remove(job)
                active.append(job)
                hits += start
            phase = job.phase
            end = min(len(job.context), start + min(left, room()))
            rebuilt += max(0, min(end, job.high_water) - start)
            cache.write(job.table, start, job.context[start:end], step)
            job.computed = end
            job.high_water = max(job.high_water, end)
            left -= end - start
            worked.add(job)
            event = dict(name=req.name, phase=phase, tokens=end - start,
                         reused=start if new else 0, pages=job.table.copy())
            if end == len(job.context):
                token = cache.sample(job.table)
                job.output.append(token)
                job.emitted.append(step)
                event["emitted"] = token
            events.append(event)

        if not worked:
            raise RuntimeError("scheduler made no progress")
        used = blocks - len(cache.free)
        peak = max(peak, used)
        trace.append(dict(step=step, tokens=budget-left, used=used, events=events))
        # A finished sequence cannot donate a page until the next iteration.
        for job in active.copy():
            if len(job.output) == job.request.limit:
                active.remove(job)
                cache.release(job.table)
        waiting = sorted([*waiting, *paused], key=lambda j: j.rank)

    by_name = {
        j.request.name: dict(output=j.output, steps=j.emitted,
                             first_token_steps=j.emitted[0] - j.request.arrival + 1,
                             max_gap=max((b-a for a, b in pairwise(j.emitted)), default=None))
        for j in jobs
    }
    return dict(steps=step, processed=sum(row["tokens"] for row in trace),
                preemptions=pauses, reused=hits, recomputed=rebuilt, peak_pages=peak,
                requests=by_name, trace=trace)
