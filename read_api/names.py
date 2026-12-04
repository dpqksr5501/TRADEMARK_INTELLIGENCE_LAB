"""Search keys for original trademark names, phonetic equivalents, and documented alternate spellings."""

import re
import unicodedata

from rapidfuzz.fuzz import ratio


MIN_NAME_SIMILARITY = 0.55
MIN_PHONETIC_SIMILARITY = 0.80
NAME_MATCH_ORDER = {
    'exact': 0,
    'alias': 1,
    'latin-fold': 2,
    'alias-latin-fold': 3,
    'phonetic': 4,
    'contains': 5,
    'fuzzy': 6,
}

# Cross-lingual phonetic normalization rules tailored for ASEAN (VN/ID/TH/PH/MY) + English Latinized marks.
_PHONETIC_SUBS = (
    (re.compile(r'ph'), 'f'),
    (re.compile(r'gh|kh'), 'k'),
    (re.compile(r'ch|sh|th'), 's'),
    (re.compile(r'[cq]'), 'k'),
    (re.compile(r'[vw]'), 'v'),
    (re.compile(r'[sz]'), 's'),
    (re.compile(r'[yij]'), 'i'),
    (re.compile(r'oo|ou'), 'u'),
    (re.compile(r'ee|ea'), 'i'),
    (re.compile(r'([a-z])\1+'), r'\1'),
)


def normalize_name(name):
    return ' '.join(unicodedata.normalize('NFKC', name).casefold().split())


def latin_fold(normalized):
    """Drop accents from Latin letters while preserving other scripts' marks."""
    if normalized.isascii():
        return normalized
    output = []
    latin = False
    for char in unicodedata.normalize('NFD', normalized):
        if unicodedata.category(char).startswith('M'):
            if not latin:
                output.append(char)
            continue
        latin = unicodedata.name(char, '').startswith('LATIN ')
        output.append('d' if char == 'đ' else char)
    return unicodedata.normalize('NFC', ''.join(output))


def phonetic_key(text):
    """Fold common cross-lingual Latin consonant/vowel confusions (e.g., KAFE <-> CAFE, PHARM <-> FARM)."""
    folded = latin_fold(normalize_name(text))
    cleaned = ''.join(ch for ch in folded if 'a' <= ch <= 'z' or '0' <= ch <= '9')
    if len(cleaned) < 3:
        return ''
    key = cleaned
    for pattern, repl in _PHONETIC_SUBS:
        key = pattern.sub(repl, key)
    return key


def word_key(text):
    """Ignore separators but keep vowel and tone marks in OCR transcriptions."""
    return ''.join(char for char in normalize_name(text)
                   if char.isalnum() or unicodedata.category(char).startswith('M'))


def name_aliases(values, name):
    if not isinstance(values, list) or len(values) > 8:
        raise ValueError('Provide a list of up to 8 trademark aliases.')
    seen = {normalize_name(name)}
    aliases = []
    for raw in values:
        if not isinstance(raw, str) or any(unicodedata.category(char).startswith('C') for char in raw):
            raise ValueError('Trademark aliases must contain 1 to 100 printable characters.')
        alias = raw.strip()
        if not 0 < len(alias) <= 100 or not any(char.isalnum() for char in alias):
            raise ValueError('Trademark aliases must contain 1 to 100 printable characters.')
        key = normalize_name(alias)
        if key not in seen:
            seen.add(key)
            aliases.append(alias)
    return aliases


def match_name(query, folded_query, name, aliases=()):
    normalized = normalize_name(name)
    if query == normalized:
        return 'exact', 1.0, None
    forms = [(normalize_name(alias), alias) for alias in aliases]
    for form, alias in forms:
        if query == form:
            return 'alias', 1.0, alias
    if folded_query:
        if folded_query == latin_fold(normalized):
            return 'latin-fold', 0.98, None
        for form, alias in forms:
            if folded_query == latin_fold(form):
                return 'alias-latin-fold', 0.97, alias
    q_phone = phonetic_key(query)
    if q_phone:
        n_phone = phonetic_key(normalized)
        if n_phone and q_phone == n_phone:
            return 'phonetic', 0.94, None
        for form, alias in forms:
            a_phone = phonetic_key(form)
            if a_phone and q_phone == a_phone:
                return 'phonetic', 0.92, alias
        if n_phone:
            p_score = ratio(q_phone, n_phone) / 100
            if p_score >= MIN_PHONETIC_SIMILARITY:
                return 'phonetic', round(0.90 * p_score, 4), None
    score = ratio(query, normalized) / 100
    if query in normalized:
        return 'contains', score, None
    if score >= MIN_NAME_SIMILARITY:
        return 'fuzzy', score, None
    return None
