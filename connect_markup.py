"""Parse synthesis markup into subtitle-aligned forced segments."""

from dataclasses import dataclass, field
import logging
import re
import unicodedata


logger = logging.getLogger(__name__)
_NEW_MARKUP_VERSION = "26071300"
_REPLACE_PREFIXES = ("[replace:", "\x01[replace:")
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
    token_ids: tuple[int, ...] = ()
    model_text: str = ""
    _tokens: tuple["_MarkupToken", ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True)
class _MarkupToken:
    """Hold one atomic raw token and both of its visible forms."""

    raw_text: str
    synthesis_text: str
    subtitle_text: str
    model_text: str
    connect_text: str | None = None
    alignment_text: str = ""
    alignment_local_offsets: tuple[int | None, ...] = ()

    @property
    def has_speech(self) -> bool:
        """Return whether this token can anchor a spoken subtitle."""
        return any(char.isalnum() for char in self.synthesis_text)

    @property
    def is_chinese_phrase(self) -> bool:
        """Identify whole Chinese connect tags, excluding mixed sub-spans."""
        return _CJK_CONNECT_SPAN_PATTERN.fullmatch(self.connect_text or "") is not None


def group_model_text(units: list[ForcedSegment]) -> str:
    """Hint phrase edges only in the group sent to the speech encoder."""
    if not any(unit.connect_spans for unit in units):
        return "".join(unit.model_text for unit in units).strip()

    # Source offsets cannot index model text after pronunciation annotations.
    parts: list[str] = []
    previous_chinese = previous_phrase = False
    for unit in units:
        if not unit._tokens:
            parts.append(unit.model_text)
            previous_chinese = previous_phrase = False
            continue
        for token in unit._tokens:
            phrase = token.is_chinese_phrase
            chinese = phrase or bool(_CJK_PATTERN.fullmatch(token.raw_text))
            if previous_chinese and chinese and (previous_phrase or phrase):
                parts.append(" ")
            parts.append(token.model_text)
            previous_chinese, previous_phrase = chinese, phrase
    return "".join(parts).strip()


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


def _is_pronunciation(raw_text: str) -> bool:
    """Distinguish explicit pronunciation from replacement and plain text."""
    return (
        raw_text.startswith(("[", "\x01["))
        and "|" in raw_text
        and not raw_text.startswith(
            ("[replace:", "\x01[replace:", "[connect:", "\x01[connect:")
        )
    )


def _build_alignment_token(
    raw_text: str,
    synthesis_text: str,
    subtitle_text: str,
    connect_text: str | None,
) -> tuple[str, tuple[int | None, ...]]:
    """Build lexical alignment characters and synthesis offset mapping."""
    if _is_pronunciation(raw_text):
        characters = "".join(
            character
            for character in subtitle_text
            if _CJK_PATTERN.fullmatch(character)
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
        else re.compile(r"\[(?:replace:[^\]]+|connect:[^\]]+|[^\]]+\|[^\]]+)\]")
    )
    plain_pattern = re.compile(
        r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*|\r\n|\n|.",
        re.DOTALL,
    )
    raw_tokens: list[str] = []
    cursor = 0
    for match in markup_pattern.finditer(text):
        raw_tokens.extend(plain_pattern.findall(text[cursor : match.start()]))
        raw_tokens.append(match.group(0))
        cursor = match.end()
    raw_tokens.extend(plain_pattern.findall(text[cursor:]))

    connect_prefix = "\x01[connect:" if is_new else "[connect:"
    connect_start_count = text.count(connect_prefix)
    connect_token_count = sum(token.startswith(connect_prefix) for token in raw_tokens)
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
        model_text = synthesis_text
        if _is_pronunciation(raw_token):
            model_text = f"<{subtitle_text}|{synthesis_text.strip().upper()}>"
        elif raw_token.startswith(_REPLACE_PREFIXES):
            model_text = synthesis_text.strip()

        # Preserve word boundaries before subtitle splitting and later regrouping.
        if tokens and (
            raw_token.startswith(_REPLACE_PREFIXES)
            or tokens[-1].raw_text.startswith(_REPLACE_PREFIXES)
        ):
            boundary = tokens[-1].model_text[-1:] + model_text[:1]
            if re.fullmatch(r"[A-Za-z0-9]{2}", boundary):
                model_text = " " + model_text
        tokens.append(
            _MarkupToken(
                model_text=model_text,
                raw_text=raw_token,
                synthesis_text=synthesis_text,
                subtitle_text=subtitle_text,
                connect_text=connect_text,
                alignment_text=alignment_text,
                alignment_local_offsets=alignment_offsets,
            )
        )
    return tokens


def replacement_alignment_text(text: str, markup_version: str | None) -> str:
    """Keep punctuation and annotated words but use spoken replacements for WhisperX."""
    return "".join(
        token.synthesis_text.strip()
        if token.raw_text.startswith(_REPLACE_PREFIXES)
        else token.subtitle_text
        for token in _tokenize(text, markup_version)
    )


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
            sub_matches = list(_CJK_CONNECT_SPAN_PATTERN.finditer(token.synthesis_text))
            if not token.is_chinese_phrase:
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
                    raise ValueError("connect offsets are invalid after normalization.")
                spans.append(ConnectSpan(sub_match.group(0), start_char, end_char))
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
        model_text="".join(token.model_text for token in tokens),
        _tokens=tuple(tokens),
    )


def _speech_atoms(tokens: list[_MarkupToken]) -> list[list[_MarkupToken]]:
    """Keep punctuation attached to a spoken atom through both splitting passes."""
    atoms: list[list[_MarkupToken]] = []
    prefix: list[_MarkupToken] = []
    open_quotes: set[str] = set()
    for token in tokens:
        if token.has_speech:
            atoms.append([*prefix, token])
            prefix = []
            continue
        raw = token.raw_text
        opening = len(raw) == 1 and unicodedata.category(raw) in {"Ps", "Pi"}
        if raw in {'"', "'"}:
            opening = raw not in open_quotes
            open_quotes.symmetric_difference_update({raw})
        if opening or prefix or not atoms:
            prefix.append(token)
        else:
            atoms[-1].append(token)
    if atoms:
        atoms[-1].extend(prefix)
    return atoms


def _ends_clause(atom: list[_MarkupToken]) -> bool:
    """Only trailing punctuation can end the current clause."""
    for token in reversed(atom):
        if token.has_speech:
            return False
        if token.raw_text in _BOUNDARY_TOKENS:
            return True
    return False


def split_segment_at_boundary(segment: ForcedSegment) -> tuple[ForcedSegment, ...]:
    """Bisect an oversized unit only between original visible markup atoms."""
    tokens = [
        part
        for token in segment._tokens
        for part in _split_replace_token_by_sentences(token)
    ]
    atoms = _speech_atoms(tokens)
    if len(atoms) < 2:
        return ()
    middle = sum(len(atom) for atom in atoms[: len(atoms) // 2])
    left = _build_segment(tokens[:middle])
    right = _build_segment(tokens[middle:])
    if left is None or right is None:
        return ()
    return left, right


def _split_replace_token_by_sentences(token: _MarkupToken) -> list[_MarkupToken]:
    """Split an oversized replacement only at matching sentence boundaries.

    Proportional cuts could drop speech when the subtitle was much shorter.
    Unmatched replacements remain atomic and must pass the model budget.
    """
    if not token.raw_text.startswith(_REPLACE_PREFIXES):
        return [token]
    sentence = re.compile(r"(?<=[。，；！？])")
    sub_parts = [p for p in sentence.split(token.subtitle_text) if p.strip()]
    syn_parts = [p for p in sentence.split(token.synthesis_text) if p.strip()]
    if len(sub_parts) != len(syn_parts) or len(sub_parts) < 2:
        return [token]
    parts: list[_MarkupToken] = []
    model_parts = [p for p in sentence.split(token.model_text) if p.strip()]
    for sub, syn, model in zip(sub_parts, syn_parts, model_parts, strict=True):
        alignment, offsets = _build_alignment_token(token.raw_text, syn, sub, None)
        parts.append(
            _MarkupToken(
                raw_text=token.raw_text,
                synthesis_text=syn,
                subtitle_text=sub,
                model_text=model,
                alignment_text=alignment,
                alignment_local_offsets=offsets,
            )
        )
    return parts


def split_forced_segments(
    text: str,
    max_char_len: int,
    markup_version: str | None = None,
) -> list[ForcedSegment]:
    """Split before synthesis and retain exact connect character offsets."""
    if max_char_len <= 0:
        raise ValueError("--max_char_len must be positive.")
    tokens: list[_MarkupToken] = []
    for token in _tokenize(text, markup_version):
        if (
            len(token.subtitle_text.strip()) > max_char_len
            or len(token.synthesis_text) > max_char_len * 3
        ):
            tokens.extend(_split_replace_token_by_sentences(token))
        else:
            tokens.append(token)

    segment_tokens: list[list[_MarkupToken]] = []
    current_tokens: list[_MarkupToken] = []
    current_length = 0
    for atom in _speech_atoms(tokens):
        length = sum(len(part.subtitle_text.strip()) for part in atom)
        if current_tokens and current_length + length > max_char_len:
            segment_tokens.append(current_tokens)
            current_tokens = []
            current_length = 0
        current_tokens.extend(atom)
        current_length += length
        if _ends_clause(atom):
            segment_tokens.append(current_tokens)
            current_tokens = []
            current_length = 0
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
