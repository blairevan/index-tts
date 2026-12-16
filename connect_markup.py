"""Parse synthesis markup into subtitle-aligned forced segments."""

from dataclasses import dataclass
import logging
import re


logger = logging.getLogger(__name__)
_NEW_MARKUP_VERSION = "26071300"
_CJK_PATTERN = re.compile(r"[\u3400-\u9fff]+\Z")
_CJK_CONNECT_SPAN_PATTERN = re.compile(r"[\u3400-\u9fff]{2,}")
_BOUNDARY_TOKENS = {
    ",",
    "，",
    "。",
    ".",
    "：",
    "；",
    ";",
    "!",
    "?",
    "！",
    "？",
    "\n",
    "\r\n",
}


@dataclass(frozen=True)
class ConnectSpan:
    """Represent one synthesis-text range that must sound continuous."""

    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class ForcedSegment:
    """Represent one pre-split IndexTTS segment and its constraints."""

    synthesis_text: str
    subtitle_text: str
    connect_spans: tuple[ConnectSpan, ...]
    alignment_text: str = ""
    alignment_source_offsets: tuple[int | None, ...] = ()


@dataclass(frozen=True)
class _MarkupToken:
    """Hold one atomic raw token and both of its visible forms."""

    raw_text: str
    synthesis_text: str
    subtitle_text: str
    connect_text: str | None = None
    alignment_text: str = ""
    alignment_local_offsets: tuple[int | None, ...] = ()


def _uses_new_markup(text: str, markup_version: str | None) -> bool:
    """Return whether text uses the control-character markup format."""
    return markup_version == _NEW_MARKUP_VERSION or (
        markup_version is None and "\x01" in text
    )


def _clean_text(
    text: str,
    markup_version: str | None,
    for_subtitle: bool,
) -> str:
    """Convert pronunciation markup to synthesis or subtitle text."""
    if _uses_new_markup(text, markup_version):
        if for_subtitle:
            text = re.sub(
                r"\x01\[replace:([^\x01]+)\x01\|[^\x01]+\x01\]",
                r"\1",
                text,
            )
            text = re.sub(
                r"\x01\[([^\x01]+)\x01\|[^\x01]+\x01\]",
                r"\1",
                text,
            )
        else:
            text = re.sub(
                r"\x01\[replace:([^\x01]+)\x01\|([^\x01]+)\x01\]",
                lambda match: f" {match.group(2)} ",
                text,
            )
            text = re.sub(
                r"\x01\[([^\x01]+)\x01\|([^\x01]+)\x01\]",
                lambda match: f" {match.group(2)} ",
                text,
            )
        return re.sub(r"\x01\[connect:([^\x01\]]+)\x01\]", r"\1", text)

    if for_subtitle:
        text = re.sub(r"\[replace:([^|\]]+)\|([^\]]+)\]", r"\1", text)
        text = re.sub(r"\[([^|\]]+)\|([^\]]+)\]", r"\1", text)
    else:
        text = re.sub(
            r"\[replace:([^|\]]+)\|([^\]]+)\]",
            lambda match: f" {match.group(2)} ",
            text,
        )
        text = re.sub(
            r"\[([^|\]]+)\|([^\]]+)\]",
            lambda match: f" {match.group(2)} ",
            text,
        )
    return re.sub(r"\[connect:([^\]]+)\]", r"\1", text)


def _extract_connect_text(
    token: str,
    markup_version: str | None,
) -> str | None:
    """Extract and validate a connect token without widening its scope."""
    if _uses_new_markup(token, markup_version):
        if not token.startswith("\x01[connect:"):
            return None
        match = re.fullmatch(r"\x01\[connect:(.*?)\x01\]", token, re.DOTALL)
    else:
        if not token.startswith("[connect:"):
            return None
        match = re.fullmatch(r"\[connect:(.*?)\]", token, re.DOTALL)
    if match is None:
        raise ValueError("Invalid connect markup syntax.")
    content = match.group(1)
    if "\x01[" in content or "[pause:" in content or "[connect:" in content:
        raise ValueError("connect does not allow nested markup or pause tags.")
    if not content.strip():
        raise ValueError("connect must contain at least one visible character.")
    return content


def _build_alignment_token(
    raw_text: str,
    synthesis_text: str,
    subtitle_text: str,
    connect_text: str | None,
) -> tuple[str, tuple[int | None, ...]]:
    """Build lexical alignment characters and synthesis offset mapping."""
    is_pronunciation = (
        "|" in raw_text
        and not raw_text.startswith("[replace:")
        and not raw_text.startswith("\x01[replace:")
    )
    if is_pronunciation:
        characters = "".join(
            character for character in subtitle_text if _CJK_PATTERN.fullmatch(character)
        )
        return characters, tuple(None for _character in characters)
    if connect_text is not None:
        characters: list[str] = []
        offsets: list[int] = []
        for index, character in enumerate(synthesis_text):
            if _CJK_PATTERN.fullmatch(character):
                characters.append(character)
                offsets.append(index)
        return "".join(characters), tuple(offsets)
    characters: list[str] = []
    offsets: list[int] = []
    for index, character in enumerate(synthesis_text):
        if _CJK_PATTERN.fullmatch(character):
            characters.append(character)
            offsets.append(index)
    return "".join(characters), tuple(offsets)


def _tokenize(
    text: str,
    markup_version: str | None,
) -> list[_MarkupToken]:
    """Tokenize text while keeping every markup expression atomic."""
    is_new = _uses_new_markup(text, markup_version)
    markup_pattern = (
        re.compile(r"\x01\[.*?\x01\]", re.DOTALL)
        if is_new
        else re.compile(
            r"\[(?:replace:[^\]]+|connect:[^\]]+|[^\]]+\|[^\]]+)\]"
        )
    )
    plain_pattern = re.compile(
        r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*|\r\n|\n|.",
        re.DOTALL,
    )
    raw_tokens: list[str] = []
    cursor = 0
    for match in markup_pattern.finditer(text):
        raw_tokens.extend(plain_pattern.findall(text[cursor:match.start()]))
        raw_tokens.append(match.group(0))
        cursor = match.end()
    raw_tokens.extend(plain_pattern.findall(text[cursor:]))

    connect_prefix = "\x01[connect:" if is_new else "[connect:"
    connect_start_count = text.count(connect_prefix)
    connect_token_count = sum(
        token.startswith(connect_prefix) for token in raw_tokens
    )
    if connect_start_count != connect_token_count:
        raise ValueError("Invalid or unclosed connect markup syntax.")

    tokens: list[_MarkupToken] = []
    for raw_token in raw_tokens:
        connect_text = _extract_connect_text(raw_token, markup_version)
        synthesis_text = _clean_text(
            raw_token,
            markup_version,
            for_subtitle=False,
        )
        subtitle_text = _clean_text(
            raw_token,
            markup_version,
            for_subtitle=True,
        )
        alignment_text, alignment_offsets = _build_alignment_token(
            raw_token,
            synthesis_text,
            subtitle_text,
            connect_text,
        )
        tokens.append(
            _MarkupToken(
                raw_text=raw_token,
                synthesis_text=synthesis_text,
                subtitle_text=subtitle_text,
                connect_text=connect_text,
                alignment_text=alignment_text,
                alignment_local_offsets=alignment_offsets,
            )
        )
    return tokens


def _build_segment(tokens: list[_MarkupToken]) -> ForcedSegment | None:
    """Build one normalized segment and adjust connect offsets for trimming."""
    raw_synthesis = "".join(token.synthesis_text for token in tokens)
    raw_subtitle = "".join(token.subtitle_text for token in tokens)
    leading_chars = len(raw_synthesis) - len(raw_synthesis.lstrip())
    synthesis_text = raw_synthesis.strip()
    subtitle_text = raw_subtitle.strip()
    if not synthesis_text or not subtitle_text:
        return None

    spans: list[ConnectSpan] = []
    alignment_characters: list[str] = []
    alignment_source_offsets: list[int | None] = []
    synthesis_cursor = 0
    for token in tokens:
        if token.connect_text is not None:
            token_start = synthesis_cursor - leading_chars
            sub_matches = list(
                _CJK_CONNECT_SPAN_PATTERN.finditer(token.synthesis_text)
            )
            is_pure_cjk = (
                len(token.connect_text) >= 2
                and _CJK_PATTERN.fullmatch(token.connect_text) is not None
            )
            if not is_pure_cjk:
                if sub_matches:
                    logger.warning(
                        "connect payload contains non-Chinese characters; "
                        "splitting into %d Chinese sub-span(s): %r",
                        len(sub_matches),
                        token.connect_text,
                    )
                else:
                    logger.warning(
                        "connect payload has no contiguous >=2 Chinese "
                        "characters; degrading to plain synthesis: %r",
                        token.connect_text,
                    )
            for sub_match in sub_matches:
                start_char = token_start + sub_match.start()
                end_char = token_start + sub_match.end()
                if start_char < 0 or end_char > len(synthesis_text):
                    raise ValueError(
                        "connect offsets are invalid after normalization."
                    )
                spans.append(
                    ConnectSpan(sub_match.group(0), start_char, end_char)
                )
        alignment_characters.extend(token.alignment_text)
        alignment_source_offsets.extend(
            None
            if local_offset is None
            else synthesis_cursor + local_offset - leading_chars
            for local_offset in token.alignment_local_offsets
        )
        synthesis_cursor += len(token.synthesis_text)
    return ForcedSegment(
        synthesis_text=synthesis_text,
        subtitle_text=subtitle_text,
        connect_spans=tuple(spans),
        alignment_text="".join(alignment_characters),
        alignment_source_offsets=tuple(alignment_source_offsets),
    )


def _split_replace_token_by_sentences(
    token: _MarkupToken,
    max_char_len: int,
) -> list[_MarkupToken]:
    """Split an oversized replace token so each piece fits max_char_len.

    Strategy:
    1. First try splitting at sentence boundaries (。，；！？) in both
       subtitle and synthesis texts.  Only use this when the sentence
       counts match exactly.
    2. Fall back to proportional splitting: cut the synthesis text into
       chunks of at most max_char_len characters, and split the
       subtitle text at the same proportional positions.
    """
    _SENTENCE_RE = re.compile(r"(?<=[。，；！？])")

    sub_parts = [p for p in _SENTENCE_RE.split(token.subtitle_text) if p.strip()]
    syn_parts = [p for p in _SENTENCE_RE.split(token.synthesis_text) if p.strip()]

    if len(sub_parts) == len(syn_parts) and len(sub_parts) > 1:
        result: list[_MarkupToken] = []
        for sub, syn in zip(sub_parts, syn_parts):
            if len(sub.strip()) <= 0 or len(syn.strip()) <= 0:
                continue
            result.append(
                _MarkupToken(
                    raw_text="",
                    synthesis_text=syn,
                    subtitle_text=sub,
                    connect_text=None,
                    alignment_text="",
                    alignment_local_offsets=(),
                )
            )
        if result:
            return result

    # Fallback: proportional split
    # Use max_char_len as the target chunk size to stay well under
    # the 120-token per-segment limit.
    chunk_size = max_char_len
    sub_text = token.subtitle_text
    syn_text = token.synthesis_text
    sub_len = len(sub_text)
    syn_len = len(syn_text)

    if syn_len <= chunk_size:
        return [token]

    result: list[_MarkupToken] = []
    sub_pos = 0
    syn_pos = 0
    while syn_pos < syn_len:
        syn_end = min(syn_pos + chunk_size, syn_len)
        sub_end = min(sub_len, int(sub_len * syn_end / syn_len)) if syn_len > 0 else sub_len
        sub_chunk = sub_text[sub_pos:sub_end]
        syn_chunk = syn_text[syn_pos:syn_end]
        if sub_chunk.strip() and syn_chunk.strip():
            result.append(
                _MarkupToken(
                    raw_text="",
                    synthesis_text=syn_chunk,
                    subtitle_text=sub_chunk,
                    connect_text=None,
                    alignment_text="",
                    alignment_local_offsets=(),
                )
            )
        sub_pos = sub_end
        syn_pos = syn_end

    return result if result else [token]


def _split_oversized_token(
    token: _MarkupToken,
    max_char_len: int,
) -> list[_MarkupToken]:
    """Split any oversized token whose synthesis_text is too long.

    When a regular token's subtitle fits max_char_len but its synthesis_text
    is unexpectedly long (e.g. math notation that expands when spoken), split
    proportionally to keep synthesis_text chunks under max_char_len.
    """
    syn_text = token.synthesis_text
    if len(syn_text) <= max_char_len * 3:
        return [token]

    sub_text = token.subtitle_text
    sub_len = len(sub_text)
    syn_len = len(syn_text)
    chunk_size = max_char_len

    result: list[_MarkupToken] = []
    sub_pos = 0
    syn_pos = 0
    while syn_pos < syn_len:
        syn_end = min(syn_pos + chunk_size, syn_len)
        sub_end = min(sub_len, int(sub_len * syn_end / syn_len)) if syn_len > 0 else sub_len
        sub_chunk = sub_text[sub_pos:sub_end]
        syn_chunk = syn_text[syn_pos:syn_end]
        if sub_chunk.strip() and syn_chunk.strip():
            result.append(
                _MarkupToken(
                    raw_text="",
                    synthesis_text=syn_chunk,
                    subtitle_text=sub_chunk,
                    connect_text=None,
                    alignment_text="",
                    alignment_local_offsets=(),
                )
            )
        sub_pos = sub_end
        syn_pos = syn_end

    return result if result else [token]


def split_forced_segments(
    text: str,
    max_char_len: int,
    markup_version: str | None = None,
) -> list[ForcedSegment]:
    """Split before synthesis and retain exact connect character offsets."""
    if max_char_len <= 0:
        raise ValueError("--max_char_len must be positive.")
    tokens = _tokenize(text, markup_version)
    clauses: list[list[_MarkupToken]] = []
    current_clause: list[_MarkupToken] = []
    pending_boundary = False
    _CLOSING_PUNCT = {"\"", "'", "”", "’", ")", "]", "}", "》", ">", "」", "』"}
    
    for token in tokens:
        if pending_boundary and token.raw_text not in _BOUNDARY_TOKENS and token.raw_text not in _CLOSING_PUNCT:
            if current_clause:
                clauses.append(current_clause)
            current_clause = []
            pending_boundary = False
            
        current_clause.append(token)
        if token.raw_text in _BOUNDARY_TOKENS:
            pending_boundary = True
            
    if current_clause:
        clauses.append(current_clause)

    segment_tokens: list[list[_MarkupToken]] = []
    for clause in clauses:
        current_tokens: list[_MarkupToken] = []
        current_length = 0
        for token in clause:
            token_length = len(token.subtitle_text.strip())
            if token_length > max_char_len and "|" in token.raw_text:
                sub_tokens = _split_replace_token_by_sentences(token, max_char_len)
                if len(sub_tokens) > 1:
                   for sub_token in sub_tokens:
                       sub_length = len(sub_token.subtitle_text.strip())
                       if (
                           current_tokens
                           and current_length + sub_length > max_char_len
                       ):
                           segment_tokens.append(current_tokens)
                           current_tokens = []
                           current_length = 0
                       current_tokens.append(sub_token)
                       current_length += sub_length
                   if current_tokens:
                       segment_tokens.append(current_tokens)
                       current_tokens = []
                       current_length = 0
                   continue
            if len(token.synthesis_text) > max_char_len:
                sub_tokens = _split_oversized_token(token, max_char_len)
                if len(sub_tokens) > 1:
                    for sub_token in sub_tokens:
                        sub_length = len(sub_token.subtitle_text.strip())
                        if (
                            current_tokens
                            and current_length + sub_length > max_char_len
                        ):
                            segment_tokens.append(current_tokens)
                            current_tokens = []
                            current_length = 0
                        current_tokens.append(sub_token)
                        current_length += sub_length
                    if current_tokens:
                        segment_tokens.append(current_tokens)
                        current_tokens = []
                        current_length = 0
                    continue
            if current_tokens and current_length + token_length > max_char_len:
                segment_tokens.append(current_tokens)
                current_tokens = []
                current_length = 0
            current_tokens.append(token)
            current_length += token_length
        if current_tokens:
            segment_tokens.append(current_tokens)

    segments = [
        segment
        for tokens_in_segment in segment_tokens
        if (segment := _build_segment(tokens_in_segment)) is not None
    ]
    if not segments:
        raise ValueError("Text contains no synthesizable subtitle units.")
    return segments
