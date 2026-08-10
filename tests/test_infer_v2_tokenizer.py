"""Tests for tokenizer validation in caller-supplied inference segments."""

import importlib
import sys
import unittest


sys.modules.pop("indextts.infer_v2", None)
infer_v2 = importlib.import_module("indextts.infer_v2")


class TokenConversionReached(Exception):
    """Stop inference after recording the tokens consumed by the model path."""


class CallerSuppliedTokenizerTests(unittest.TestCase):
    """Verify supplied segments consume the exact validated token sequence."""

    def test_tokenizes_each_supplied_segment_once_and_consumes_validated_tokens(
        self,
    ) -> None:
        """Keep validation and consumption on one stateful tokenizer result."""
        class StatefulTokenizer:
            """Return a different malformed value if tokenized more than once."""

            unk_token_id = -1

            def __init__(self) -> None:
                """Initialize observable tokenizer state."""
                self.tokenize_calls = 0
                self.converted_tokens = None

            def tokenize(self, _text):
                """Return valid tokens once and a string on any repeated call."""
                self.tokenize_calls += 1
                if self.tokenize_calls == 1:
                    return ["validated"]
                return "unvalidated"

            def convert_tokens_to_ids(self, tokens):
                """Record consumed tokens and stop before acoustic generation."""
                self.converted_tokens = list(tokens)
                raise TokenConversionReached

        tokenizer = StatefulTokenizer()
        model = infer_v2.IndexTTS2.__new__(infer_v2.IndexTTS2)
        model.gr_progress = None
        model.cache_spk_cond = object()
        model.cache_spk_audio_prompt = "voice.wav"
        model.cache_s2mel_style = object()
        model.cache_s2mel_prompt = object()
        model.cache_mel = object()
        model.cache_emo_cond = object()
        model.cache_emo_audio_prompt = "voice.wav"
        model.tokenizer = tokenizer

        generator = model.infer_generator(
            spk_audio_prompt="voice.wav",
            text="ignored",
            output_path="output.wav",
            presegmented_texts=["supplied segment"],
        )

        with self.assertRaises(TokenConversionReached):
            next(generator)

        self.assertEqual(1, tokenizer.tokenize_calls)
        self.assertEqual(["validated"], tokenizer.converted_tokens)


if __name__ == "__main__":
    unittest.main()
