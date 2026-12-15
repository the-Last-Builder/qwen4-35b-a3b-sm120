"""CPU regression tests for the replay protocol; no model or GPU required."""

import json
import unittest
from time import perf_counter
from unittest.mock import MagicMock

from build_agent_trace import WORDS, build, select, stats
from replay_agent_trace import completion, schedule, summarize
from verify_parity import compare


class WordTokenizer:
    def encode(self, text, **kwargs):
        return [WORDS.index(word) for word in text.split()]


class TraceTest(unittest.TestCase):
    def test_reconstructed_prefixes_and_original_bursts(self):
        source = [
            {"input_length": 1025, "output_length": 32, "timestamp": timestamp, "hash_ids": keys}
            for timestamp, keys in ((50, [1, 2, 3]), (50, [1, 2, 4]), (1050, [5, 2, 4]))
        ]
        window = select(source, 0, 3)
        rows = list(build(window, WordTokenizer()))
        self.assertEqual(rows, list(build(window, WordTokenizer())))
        a, b, c = (r["prompt"].split() for r in rows)
        self.assertEqual(a[:1024], b[:1024])
        self.assertNotEqual(b[:512], c[:512])
        self.assertEqual(b[512:], c[512:])
        self.assertAlmostEqual(stats(rows)["prefix_block_reuse_ratio"], 2 / 6)
        self.assertEqual(schedule(rows, 1.5), [0, 0, 2])

    def test_token_agreement_is_not_text_agreement(self):
        result = compare(
            {"text": "same", "token_ids": [1, 2, 3]}, {"text": "same", "token_ids": [1, 9, 3]}
        )
        self.assertTrue(result["text_equal"])
        self.assertFalse(result["tokens_equal"])
        self.assertEqual(result["common_prefix_tokens"], 1)
        self.assertEqual(result["matching_positions"], 2)


class StreamTest(unittest.IsolatedAsyncioTestCase):
    async def read(self, events):
        session = MagicMock()
        response = session.post.return_value.__aenter__.return_value
        response.status = 200
        response.content.__aiter__.return_value = [
            b"data: " + (json.dumps(e).encode() if isinstance(e, dict) else e) for e in events
        ]
        return await completion(session, {"return_token_ids": True}, perf_counter())

    async def test_token_events_ignore_empty_metadata(self):
        result = await self.read(
            [
                {"choices": [{"text": "", "prompt_token_ids": [8]}]},
                {"choices": [{"text": "", "token_ids": [7]}]},
                {"choices": [{"text": "word", "token_ids": [9], "finish_reason": "length"}]},
                {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2}},
                b"[DONE]",
            ]
        )
        self.assertEqual(result["token_events"], 2)
        self.assertEqual(len(result["itl_ms"]), 1)
        self.assertAlmostEqual(result["itl_ms"][0], result["tpot_ms"])
        result["schedule_lag_ms"] = 0
        report = summarize([result, {"error": "HTTP 500", "schedule_lag_ms": 0}], 1, 2, 2, None)
        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["agg_output_tok_s"], 1)

    async def test_truncated_stream_cannot_be_counted_as_success(self):
        with self.assertRaisesRegex(ValueError, "without"):
            await self.read([{"choices": [{"text": "partial", "token_ids": [7]}]}])


if __name__ == "__main__":
    unittest.main()
