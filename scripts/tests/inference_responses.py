"""Offline checks for the OpenResponses qualification helpers."""

import json
import unittest

from lib.inference_checks import responses_sse, responses_text, schema_value


class ResponsesCheckTests(unittest.TestCase):
    def test_schema_value_accepts_only_the_exact_shape(self):
        self.assertEqual(schema_value('{"city":"Paris","population_millions":2,"is_capital":true}')["city"],
                         "Paris")
        for text in ("The sea is wide and blue", '{"city":"Rome","population_millions":3,"is_capital":true}',
                     '{"city":"Paris","population_millions":2.5,"is_capital":true}',
                     '{"city":"Paris","population_millions":true,"is_capital":true}',
                     '{"city":"Paris","population_millions":2,"is_capital":true,"extra":1}',
                     '{"city":"Paris","population_millions":2}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                schema_value(text)

    def test_text_requires_a_completed_turn(self):
        response = {"status": "completed", "output": [
            {"type": "reasoning", "content": [{"type": "output_text", "text": "hidden"}]},
            {"type": "message", "content": [{"type": "output_text", "text": "a"},
                                            {"type": "refusal", "refusal": "x"},
                                            {"type": "output_text", "text": "b"}]}]}
        self.assertEqual(responses_text(response), "ab")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            responses_text({**response, "status": "incomplete"})

    def test_sse_frames_split_on_lf_and_crlf(self):
        events = [{"type": "response.created"}, {"type": "response.output_text.delta", "delta": "{"}]
        body = (f"event: a\ndata: {json.dumps(events[0])}\n\n"
                f"event: b\r\ndata: {json.dumps(events[1])}\r\n\r\ndata: [DONE]\n\n")
        self.assertEqual(responses_sse(body), events)


if __name__ == "__main__":
    unittest.main()
