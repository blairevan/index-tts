"""Shared tokenizer boundary validation for synthesis planning."""

from typing import Protocol, Sequence


class TextTokenCounter(Protocol):
    """Describe the tokenizer contract used by synthesis grouping."""

    def tokenize(self, text: str) -> Sequence[str]:
        """Return model token strings for one input."""


def count_model_tokens(tokenizer: TextTokenCounter, text: str) -> int:
    """Count model tokens after validating the tokenizer boundary."""
    tokens = tokenizer.tokenize(text)
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise TypeError("Tokenizer must return a sequence of token strings.")
    if any(not isinstance(token, str) for token in tokens):
        raise TypeError("Tokenizer must return a sequence of token strings.")
    return len(tokens)
