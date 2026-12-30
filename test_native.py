"""Offline checks for the vLLM metric reader and benchmark settings."""

import contextlib
import io
import json
import unittest

import native


def exposition(samples):
    return "\n".join(
        f'vllm:{name}{{engine="0",model_name="model with spaces"}} {value}'
        for name, value in samples.items()
    )


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.before = dict.fromkeys(native.FIELDS, 10.0)
        self.before[native.CACHE] = 0.1
        self.after = self.before.copy()
        self.after.update(
            kv_cache_usage_perc=0.0,
            prefix_cache_queries_total=110,
            prefix_cache_hits_total=85,
            generation_tokens_total=18,
            num_preemptions_total=11,
        )
        for key, name in native.LATENCIES.items():
            self.after[name + "_count"] += 6 if key == "itl" else 2
            self.after[name + "_sum"] += 0.030
        self.result = dict(completed=2, failed=0, duration=0.5, total_input_tokens=100,
                           total_output_tokens=8, output_throughput=16, mean_ttft_ms=17,
                           p99_ttft_ms=21, mean_itl_ms=6, p99_itl_ms=7)

    def report(self):
        return native.summarize(self.before, self.after, 0.5, self.result, 2)

    def test_parse_ignores_other_metrics_and_labels(self):
        text = "# HELP sample\nvllm:other 123\n" + exposition(self.after)
        self.assertEqual(native.parse_metrics(text), self.after)

    def test_bad_exposition_is_not_reported_as_zero(self):
        full = exposition(self.after)
        for text in ["", full + "\nvllm:kv_cache_usage_perc 0.1",
                     exposition({**self.after, native.CACHE: "NaN"}),
                     exposition({**self.after, native.CACHE: 1.1})]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                native.parse_metrics(text)

    def test_trial_deltas_separate_server_and_client_latency(self):
        report = self.report()
        server = report["server"]
        self.assertAlmostEqual(server["mean"]["queue_ms"], 15)
        self.assertAlmostEqual(server["mean"]["itl_ms"], 5)
        self.assertEqual(report["client"]["mean_itl_ms"], 6)
        self.assertEqual(server["prefix_hit_fraction"], 0.75)
        self.assertEqual(server["preemptions"], 1)
        self.assertEqual(server["kv_usage_fraction"],
                         {"before": 0.1, "sampled_max": 0.5, "after": 0})

    def test_disabled_cache_has_no_denominator(self):
        self.after.update(prefix_cache_queries_total=10, prefix_cache_hits_total=10)
        self.assertIsNone(self.report()["server"]["prefix_hit_fraction"])

    def test_reject_reset_extra_traffic_and_inconsistent_counters(self):
        for name, value in [("generation_tokens_total", 19), ("num_preemptions_total", 0),
                            ("prefix_cache_hits_total", 111),
                            ("time_to_first_token_seconds_count", 13)]:
            with self.subTest(field=name), self.assertRaises(ValueError):
                native.summarize(self.before, {**self.after, name: value}, 0.5, self.result, 2)

    def test_failed_or_partial_run_aborts(self):
        for changes in [{"failed": 1}, {"completed": 1}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                native.summarize(self.before, self.after, 0.5, {**self.result, **changes}, 2)


class CommandTests(unittest.TestCase):
    def test_repeatable_prompts_isolated_across_trials(self):
        def flags():
            cmd = native.cli_command(native.options(["--prefix", "0"]), "out")
            self.assertEqual(cmd[:3], ["vllm", "bench", "serve"])
            self.assertEqual(cmd[cmd.index("--base-url") + 1], "http://127.0.0.1:18765")
            self.assertEqual(cmd[cmd.index("--random-prefix-len") + 1], "0")
            self.assertEqual(cmd[cmd.index("--ready-check-timeout-sec") + 1], "0")
            return json.loads(cmd[cmd.index("--extra-body") + 1])["cache_salt"]
        self.assertNotEqual(flags(), flags())

    def test_invalid_workloads_rejected(self):
        for name, value in [("requests", "0"), ("port", "65536"), ("prefix", "-1"),
                            ("suffix", "0"), ("output", "1"), ("concurrency", "0")]:
            with self.subTest(flag=name), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    native.options(["--" + name, value])


if __name__ == "__main__":
    unittest.main()
