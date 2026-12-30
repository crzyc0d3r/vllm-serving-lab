import random
import unittest

from cache import Cache, predict, project
from lab import capacity, examples
from scheduler import Request, run


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = examples()

    def test_barrier_limits_admission(self):
        fixed, continuous = self.runs["fixed"], self.runs["continuous"]
        self.assertEqual((fixed["steps"], continuous["steps"]), (13, 8))
        self.assertEqual(fixed["processed"], continuous["processed"])
        for name in fixed["requests"]:
            self.assertEqual(fixed["requests"][name]["output"],
                             continuous["requests"][name]["output"])
        self.assertEqual(continuous["requests"]["Maya"]["steps"][0], 4)
        self.assertEqual(continuous["requests"]["Leo"]["steps"][0], 6)

    def test_decode_budget_and_last_prompt_chunk(self):
        chunks = self.runs["chunked"]["trace"]
        self.assertEqual([e["tokens"] for e in chunks[1]["events"]], [1, 1, 8190])
        self.assertEqual(chunks[3]["events"][-1]["tokens"], 3620)
        self.assertEqual(self.runs["chunked"]["requests"]["Priya"]["steps"], [4, 5])

    def test_noncontiguous_pages_and_prefix_invalidation(self):
        shared = self.runs["shared"]
        events = shared["trace"][1]["events"]
        self.assertEqual(events[0]["pages"], [0, 1, 2, 3, 4])
        self.assertEqual(events[1]["pages"], [0, 1, 2, 5])
        self.assertEqual(shared["reused"], 192)
        self.assertEqual(self.runs["changed"]["reused"], 0)

    def test_preemption_preserves_text(self):
        pressure, roomy = self.runs["pressure"], self.runs["roomy"]
        self.assertEqual((pressure["preemptions"], pressure["recomputed"]), (1, 4))
        self.assertEqual(pressure["requests"]["Sam"]["steps"], [1, 6, 7, 8])
        for name in ("Alex", "Sam"):
            self.assertEqual(pressure["requests"][name]["output"],
                             roomy["requests"][name]["output"])

    def test_exact_page_capacity(self):
        self.assertEqual(capacity()["conversations"], 13)
        self.assertEqual(capacity(tokens=32768)["conversations"], 12)
        self.assertEqual(capacity(tokens=32768, reserved_gib=8)["conversations"], 8)
        self.assertEqual(capacity(tokens=32769)["pages"], 513)
        with self.assertRaises(ValueError):
            capacity(gpu_gib=32)

    def test_parent_chain_survives_suffix_eviction(self):
        pool = Cache(3, 2, True)
        first = []
        pool.write(first, 0, (1, 2, 3, 4), 1)
        self.assertEqual(pool.attach((1, 2, 3, 4, 5), 1), [])
        pool.release(first)
        # Allocate the never-used page and recycle the old suffix.
        second = []
        pool.write(second, 0, (7, 8, 3, 4), 2)
        self.assertEqual(pool.attach((1, 2, 3, 4, 5), 3), [0])
        self.assertEqual(pool.attach((7, 8, 3, 4, 5), 3), second)
        self.assertEqual(pool.attach((7, 8, 3, 4), 3), second[:1])

    def test_duplicate_block_survives_eviction_of_first_copy(self):
        result = run([Request("A", (1, 2), 1), Request("B", (1, 2, 3), 3),
                      Request("C", (8, 9, 10, 11, 12), 1, 2),
                      Request("D", (1, 2, 4), 1, 3)], blocks=5, size=2)
        self.assertEqual(result["reused"], 2)
        self.assertEqual(result["processed"], 13)
        self.assertEqual(result["trace"][2]["events"][-1]["pages"][0], 1)

    def test_reference_counts_pin_shared_blocks(self):
        pool = Cache(2, 2, True)
        table = []
        pool.write(table, 0, (1, 2, 3), 1)
        other = pool.attach((1, 2, 4), 2)
        pool.release(table)
        self.assertEqual(list(pool.free), [1])
        pool.write(other, 2, (4,), 2)
        self.assertEqual(pool.sample(other), predict([project(t, i)
                         for i, t in enumerate((1, 2, 4))]))
        pool.release(other)
        self.assertEqual(set(pool.free), {0, 1})

    def test_full_prompt_hit_still_needs_logits(self):
        result = run([Request("A", (1, 2, 3, 4), 1),
                      Request("B", (1, 2, 3, 4), 1, 7)], size=2, blocks=2)
        self.assertEqual(result["reused"], 2)
        self.assertEqual(result["requests"]["B"]["first_token_steps"], 1)
        self.assertEqual(result["trace"][-1]["tokens"], 2)

    def test_refuse_invalid_workloads(self):
        request = Request("x", (3, 4), 3)
        for jobs, opts in [([], {}), ([request, request], {}), ([request], {"budget": 0}),
                           ([request], {"size": 1, "blocks": 3}),
                           ([Request("empty", (), 1)], {})]:
            with self.assertRaises(ValueError):
                run(jobs, **opts)

    def test_random_schedules_match_uncached_attention(self):
        rng = random.Random(3)
        for i in range(200):
            size, blocks = rng.randint(1, 5), rng.randint(2, 10)
            budget = rng.randint(1, 25)
            jobs = []
            for j in range(rng.randint(1, 7)):
                n = rng.randint(1, size * blocks)
                prompt = tuple(rng.randrange(3) for _ in range(n))
                limit = rng.randint(1, min(8, size * blocks - n + 1))
                jobs.append(Request(str(j), prompt, limit, rng.randint(1, 6)))
            result = run(jobs, size=size, blocks=blocks, slots=rng.randint(1, 6),
                         budget=budget, fixed=bool(i % 2), reuse=i % 3 != 0)
            for row in result["trace"]:
                self.assertLessEqual(row["tokens"], budget)
                self.assertLessEqual(row["used"], blocks)
            for job in jobs:
                context = list(job.prompt)
                out = result["requests"][job.name]["output"]
                self.assertEqual(len(out), job.limit)
                for token in out:
                    self.assertEqual(token, predict([project(t, k)
                                     for k, t in enumerate(context)]))
                    context.append(token)


if __name__ == "__main__":
    unittest.main()
