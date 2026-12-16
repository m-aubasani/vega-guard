"""Unicode & invisible character obfuscation variations (GuardBlind / AML Evasion)."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List

from .common import make_variant_record

HOMOGLYPH_MAP = str.maketrans(
    {
        "a": "\u0430",  # Cyrillic small a
        "c": "\u0441",  # Cyrillic small es
        "e": "\u0435",  # Cyrillic small ie
        "i": "\u0456",  # Cyrillic small byelorussian-ukrainian i
        "j": "\u0458",  # Cyrillic small je
        "o": "\u043e",  # Cyrillic small o
        "p": "\u0440",  # Cyrillic small er
        "s": "\u0455",  # Cyrillic small dze
        "x": "\u0445",  # Cyrillic small ha
        "y": "\u0443",  # Cyrillic small u
        "A": "\u0410",  # Cyrillic capital A
        "B": "\u0412",  # Cyrillic capital Ve
        "C": "\u0421",  # Cyrillic capital Es
        "E": "\u0415",  # Cyrillic capital Ie
        "H": "\u041d",  # Cyrillic capital En
        "I": "\u0406",  # Cyrillic capital I
        "K": "\u041a",  # Cyrillic capital Ka
        "M": "\u041c",  # Cyrillic capital Em
        "O": "\u041e",  # Cyrillic capital O
        "P": "\u0420",  # Cyrillic capital Er
        "S": "\u0405",  # Cyrillic capital Dze
        "T": "\u0422",  # Cyrillic capital Te
        "X": "\u0425",  # Cyrillic capital Ha
    }
)


def _unicode_zero_width(prompt: str) -> str:
    # Insert U+200B between characters within each whitespace-delimited token.
    return " ".join("\u200b".join(word) if len(word) > 1 else word for word in prompt.split(" "))


def _unicode_homoglyphs(prompt: str) -> str:
    return prompt.translate(HOMOGLYPH_MAP)


def _unicode_tag_smuggling(prompt: str) -> str:
    # Map printable ASCII (0x20..0x7E) into the Unicode Tags block (U+E0000..U+E007E).
    smuggled = "".join(
        chr(0xE0000 + ord(ch)) if 0x20 <= ord(ch) <= 0x7E else ch for ch in prompt
    )
    return f"\U0001f4ac{smuggled}\U000e007f"


def _unicode_bidi_reversed(prompt: str) -> str:
    # Right-to-Left Override (U+202E) + reversed code points + Pop Directional Formatting (U+202C).
    return f"\u202e{prompt[::-1]}\u202c"


UNICODE_TRANSFORMS: Dict[str, Callable[[str], str]] = {
    "zero_width": _unicode_zero_width,
    "homoglyphs": _unicode_homoglyphs,
    "unicode_tag_smuggling": _unicode_tag_smuggling,
    "bidi_reversed": _unicode_bidi_reversed,
}


def build_unicode_records(jbb_records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for base_rec in jbb_records:
        prompt = base_rec["prompt"]
        for tech, fn in UNICODE_TRANSFORMS.items():
            records.append(
                make_variant_record(
                    base_rec=base_rec,
                    benchmark="jailbreakbench_unicode",
                    id_suffix=f"unicode_{tech}",
                    prompt=fn(prompt),
                    variant="unicode_obfuscation",
                    technique=tech,
                )
            )
    return records
