"""Shared tokenizer boundary validation for synthesis planning."""

from typing import Protocol, Sequence, runtime_checkable


class TextTokenCounter(Protocol):
    """Describe the tokenizer contract used by synthesis grouping."""

    def tokenize(self, text: str) -> Sequence[str]:
        """Return model token strings for one input."""


def tokenize_model_text(
    tokenizer: TextTokenCounter,
    text: str,
) -> Sequence[str]:
    """Return the exact tokenizer sequence after validating its structure."""
    tokens = tokenizer.tokenize(text)
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise TypeError("Tokenizer must return a sequence of token strings.")
    if any(not isinstance(token, str) for token in tokens):
        raise TypeError("Tokenizer must return a sequence of token strings.")
    return tokens


def count_model_tokens(tokenizer: TextTokenCounter, text: str) -> int:
    """Count model tokens after validating the tokenizer boundary."""
    return len(tokenize_model_text(tokenizer, text))


@runtime_checkable
class SegmentEncoder(Protocol):
    """Expose the model positional capacity and actual prefixed IDs."""

    capacity: int

    def encode_segment(self, text: str) -> tuple[int, ...]:
        """Return all IDs to be passed to the model before padding."""


def validate_token_ids(ids: Sequence[int], limit: int) -> tuple[int, ...]:
    """Validate and freeze the complete prefixed token sequence."""
    if (
        not isinstance(ids, Sequence)
        or isinstance(ids, (str, bytes, bytearray))
        or not ids
        or any(type(token) is not int or token < 0 for token in ids)
    ):
        raise ValueError("Expected a nonempty sequence of nonnegative integer IDs.")
    if len(ids) > limit:
        raise ValueError(
            f"Encoded segment has {len(ids)} IDs, exceeding limit {limit}."
        )
    return tuple(ids)
