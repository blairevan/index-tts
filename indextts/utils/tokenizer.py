"""Offline IndexTTS 2.5 text encoding using the checkpoint's ordered vocabulary.

Language and special-token order follow upstream d9e41aac. Token IDs are
checkpoint parameters, so even unused languages must keep their positions.
"""

import base64
import os
import re
from functools import lru_cache

import tiktoken

from indextts.utils.front import TextNormalizer

LANGUAGES = {
    "en": "english",
    "zh": "chinese",
    "de": "german",
    "es": "spanish",
    "ru": "russian",
    "ko": "korean",
    "fr": "french",
    "ja": "japanese",
    "pt": "portuguese",
    "tr": "turkish",
    "pl": "polish",
    "ca": "catalan",
    "nl": "dutch",
    "ar": "arabic",
    "sv": "swedish",
    "it": "italian",
    "id": "indonesian",
    "hi": "hindi",
    "fi": "finnish",
    "vi": "vietnamese",
    "he": "hebrew",
    "uk": "ukrainian",
    "el": "greek",
    "ms": "malay",
    "cs": "czech",
    "ro": "romanian",
    "da": "danish",
    "hu": "hungarian",
    "ta": "tamil",
    "no": "norwegian",
    "th": "thai",
    "ur": "urdu",
    "hr": "croatian",
    "bg": "bulgarian",
    "lt": "lithuanian",
    "la": "latin",
    "mi": "maori",
    "ml": "malayalam",
    "cy": "welsh",
    "sk": "slovak",
    "te": "telugu",
    "fa": "persian",
    "lv": "latvian",
    "bn": "bengali",
    "sr": "serbian",
    "az": "azerbaijani",
    "sl": "slovenian",
    "kn": "kannada",
    "et": "estonian",
    "mk": "macedonian",
    "br": "breton",
    "eu": "basque",
    "is": "icelandic",
    "hy": "armenian",
    "ne": "nepali",
    "mn": "mongolian",
    "bs": "bosnian",
    "kk": "kazakh",
    "sq": "albanian",
    "sw": "swahili",
    "gl": "galician",
    "mr": "marathi",
    "pa": "punjabi",
    "si": "sinhala",
    "km": "khmer",
    "sn": "shona",
    "yo": "yoruba",
    "so": "somali",
    "af": "afrikaans",
    "oc": "occitan",
    "ka": "georgian",
    "be": "belarusian",
    "tg": "tajik",
    "sd": "sindhi",
    "gu": "gujarati",
    "am": "amharic",
    "yi": "yiddish",
    "lo": "lao",
    "uz": "uzbek",
    "fo": "faroese",
    "ht": "haitian creole",
    "ps": "pashto",
    "tk": "turkmen",
    "nn": "nynorsk",
    "mt": "maltese",
    "sa": "sanskrit",
    "lb": "luxembourgish",
    "my": "myanmar",
    "bo": "tibetan",
    "tl": "tagalog",
    "mg": "malagasy",
    "as": "assamese",
    "tt": "tatar",
    "haw": "hawaiian",
    "ln": "lingala",
    "ha": "hausa",
    "ba": "bashkir",
    "jw": "javanese",
    "su": "sundanese",
    "yue": "cantonese",
    "minnan": "minnan",
    "wuyu": "wuyu",
    "dialect": "dialect",
    "zh/en": "zh/en",
    "en/zh": "en/zh",
    "common": "common",
}

# 增加 LANGUAGE_DICT 用于映射
LANGUAGE_DICT = {lang: index for index, lang in enumerate(LANGUAGES.keys())}

# language code lookup by name, with a few language aliases
TO_LANGUAGE_CODE = {
    **{language: code for code, language in LANGUAGES.items()},
    "burmese": "my",
    "valencian": "ca",
    "flemish": "nl",
    "haitian": "ht",
    "letzeburgesch": "lb",
    "pushto": "ps",
    "panjabi": "pa",
    "moldavian": "ro",
    "moldovan": "ro",
    "sinhalese": "si",
    "castilian": "es",
    "mandarin": "zh",
}

AUDIO_EVENT = {
    "ASR": "ASR",
    "AED": "AED",
    "SER": "SER",
    "Speech": "Speech",
    "/Speech": "/Speech",
    "BGM": "BGM",
    "/BGM": "/BGM",
    "Laughter": "Laughter",
    "/Laughter": "/Laughter",
    "Applause": "Applause",
    "/Applause": "/Applause",
}

EMOTION = {
    "HAPPY": "HAPPY",
    "SAD": "SAD",
    "ANGRY": "ANGRY",
    "NEUTRAL": "NEUTRAL",
}

TTS_Vocal_Token = {
    "TTS/B": "TTS/B",
    "TTS/O": "TTS/O",
    "TTS/Q": "TTS/Q",
    "TTS/A": "TTS/A",
    "TTS/CO": "TTS/CO",
    "TTS/CL": "TTS/CL",
    "TTS/H": "TTS/H",
    **{f"TTS/SP{i:02d}": f"TTS/SP{i:02d}" for i in range(1, 14)},
}


def lang_to_token(lang: str) -> int:
    """Resolve the upstream language embedding index."""
    lang = lang.lower()
    if lang not in LANGUAGE_DICT:
        lang = "common"
    return LANGUAGE_DICT[lang]


@lru_cache(maxsize=None)
def get_encoding(
    name: str = "gpt2", num_languages: int = 99, model_dir: str = "checkpoints"
) -> tiktoken.Encoding:
    """Build the upstream encoding from the local checkpoint vocabulary."""
    vocab_path = os.path.join(model_dir, f"{name}.tiktoken")

    with open(vocab_path, encoding="ascii") as vocab:
        ranks = {
            base64.b64decode(token): int(rank)
            for token, rank in (line.split() for line in vocab if line.strip())
        }
    n_vocab = len(ranks)
    special_tokens = {}

    specials = [
        "<|endoftext|>",
        "<|startoftranscript|>",
        *[f"<|{lang}|>" for lang in list(LANGUAGES.keys())[:num_languages]],
        *[f"<|{audio_event}|>" for audio_event in list(AUDIO_EVENT.keys())],
        *[f"<|{emotion}|>" for emotion in list(EMOTION.keys())],
        "<|translate|>",
        "<|transcribe|>",
        "<|startoflm|>",
        "<|startofprev|>",
        "<|nospeech|>",
        "<|notimestamps|>",
        *[
            f"<|SPECIAL_TOKEN_{i}|>" for i in range(1, 31)
        ],  # register special tokens for ASR
        *[
            f"<|{tts}|>" for tts in list(TTS_Vocal_Token.keys())
        ],  # register special tokens for TTS
        *[f"<|{i * 0.02:.2f}|>" for i in range(1501)],
    ]

    for token in specials:
        special_tokens[token] = n_vocab
        n_vocab += 1

    return tiktoken.Encoding(
        name=os.path.basename(vocab_path),
        explicit_n_vocab=n_vocab,
        pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
        mergeable_ranks=ranks,
        special_tokens=special_tokens,
    )


def apply_pronunciation_annotations(text: str) -> str:
    """Wrap Chinese and English pronunciations in their respective model tokens."""

    def replace_reading(match: re.Match[str]) -> str:
        """Choose the pronunciation alphabet from the annotated word."""
        alphabet = 2 if re.search(r"[\u4e00-\u9fff]", match[1]) else 1
        tag = f"<|SPECIAL_TOKEN_{alphabet}|>"
        return f"{tag}{match[2].upper()}{tag}"

    return TextNormalizer.G2P_PRONUNCIATION_ANNOTATION_PATTERN.sub(
        replace_reading, text
    )


class ModelTokenizer:
    """Normalize and encode a complete 2.5 synthesis group before inference."""

    def __init__(self, model_dir: str, capacity: int, lang: str = "zh") -> None:
        """Load local vocabulary, normalization rules and optional glossary."""
        self.lang = lang.lower()
        if self.lang not in {"zh", "en"}:
            raise ValueError(f"Unsupported synthesis language: {lang}")
        if capacity <= 2:
            raise ValueError(
                "Text capacity must leave space for two reserved positions."
            )
        self.capacity = capacity
        self.encoding = get_encoding(
            name="multilingual_zh_ja_yue_char_del", model_dir=model_dir
        )
        self.text_process = TextNormalizer(enable_glossary=True)
        self.text_process.load()
        glossary = os.path.join(model_dir, "glossary.yaml")
        if os.path.exists(glossary):
            self.text_process.load_glossary_from_yaml(glossary)

    def normalize_segment(self, text: str) -> str:
        """Share the model's spoken number and glossary forms with WhisperX."""
        normalizer = self.text_process
        # Preserve a Chinese pause before the normalizer turns each dash into a minus.
        text = text.replace("——", "，").replace("●", " ")
        # Linux WeText expands uppercase No. even when no item number follows.
        text = re.sub(r"(?i)\bno\.(?!\s*\d)(?=\s|$|[”’\"'])", "no.", text)
        text = normalizer.clean_pattern.sub(
            lambda m: normalizer.char_rep_map[m[0]], text
        )
        normalized = normalizer.normalize(text, english=self.lang == "en").lower()
        if not normalized.strip():
            raise ValueError("No text remains after normalization.")
        return normalized

    def encode_segment(self, text: str) -> tuple[int, ...]:
        """Return actual IDs including the language prefix, without trailing padding."""
        normalized = self.normalize_segment(text)
        annotated = apply_pronunciation_annotations(normalized)
        body = re.sub(r"<\|([^|]+)\|>", lambda m: f"<|{m[1].upper()}|>", annotated)
        return tuple(
            self.encoding.encode(f"<|{self.lang}|> {body}", allowed_special="all")
        )
