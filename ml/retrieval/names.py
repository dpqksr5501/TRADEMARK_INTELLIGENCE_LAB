"""Search keys for original trademark names, dominant parts (요부), cross-script phonetics, and aliases."""

import re
import unicodedata

from rapidfuzz.fuzz import ratio


MIN_NAME_SIMILARITY = 0.55
MIN_PHONETIC_SIMILARITY = 0.78
NAME_MATCH_ORDER = {
    'exact': 0,
    'alias': 1,
    'latin-fold': 2,
    'alias-latin-fold': 3,
    'dominant-exact': 4,
    'phonetic': 5,
    'contains': 6,
    'fuzzy': 7,
}

# Non-distinctive corporate / generic suffixes and prefixes stripped during dominant-part (요부) extraction.
_GENERIC_TOKENS = frozenset({
    '주식회사', '유한회사', '합자회사', '합명회사', '사단법인', '재단법인',
    '주', '유', '코리아', '글로벌', '인터내셔널', '그룹', '홀딩스', '컴퍼니',
    '카페', '커피', '스튜디오', '랩', '랩스', '샵', '스토어', '마트', '몰', '오피셜',
    'co', 'ltd', 'inc', 'corp', 'corporation', 'llc', 'llp', 'gmbh', 'sa', 'pte', 'bhd', 'sdn',
    'company', 'group', 'holdings', 'korea', 'kr', 'global', 'international', 'intl',
    'cafe', 'coffee', 'studio', 'lab', 'labs', 'shop', 'store', 'mart', 'mall', 'brand', 'official',
    'the', 'of', 'and', 'by', '24', '365',
})

_CORP_PAREN_RE = re.compile(r'\(\s*(?:주|유|사|재)\s*\)|㈜|㈲')

# Hangul Jamo tables (Unicode 0xAC00..0xD7A3) for zero-dependency phonetic romanization.
_CHOSEONG = (
    'g', 'k', 'n', 'd', 't', 'r', 'm', 'b', 'p',
    's', 's', '', 'j', 'j', 'ch', 'k', 't', 'p', 'h',
)
_JUNGSEONG = (
    'a', 'a', 'ya', 'ya', 'u', 'a', 'yu', 'ya', 'o', 'wa', 'wa',
    'wa', 'yo', 'u', 'wo', 'wa', 'wi', 'yu', 'u', 'i', 'i',
)
_JONGSEONG = (
    '', 'k', 'k', 'k', 'n', 'n', 'n', 't', 'l', 'k', 'm', 'p', 'l', 'l',
    'p', 'l', 'm', 'p', 'p', 't', 't', 'ng', 't', 't', 'k', 't', 'p', 't',
)

# Cross-lingual phonetic normalization rules tailored for Korean + English + ASEAN (VN/ID/TH/PH/MY).
_PHONETIC_SUBS = (
    (re.compile(r'ph'), 'f'),
    (re.compile(r'gh|kh'), 'k'),
    (re.compile(r'ch|sh|th'), 's'),
    (re.compile(r'[cq]'), 'k'),
    (re.compile(r'ck'), 'k'),
    (re.compile(r'er(?=[bcdfghjklmnpqrstvwxyz]|$)'), 'u'),          # -er -> 어 (DOCKER -> tuku, NAVER -> napu)
    (re.compile(r'([aeiou])r(?=[bcdfghjklmnpqrstvwxyz]|$)'), r'\1'),  # Non-rhotic loanword R (STARBUCKS)
    (re.compile(r'wa'), 'v'),
    (re.compile(r'[vw]'), 'p'),
    (re.compile(r'[sz]'), 's'),
    (re.compile(r'x'), 'ks'),
    (re.compile(r'[bp]'), 'p'),
    (re.compile(r'[dt]'), 't'),
    (re.compile(r'[gk]'), 'k'),
    (re.compile(r'[lr]'), 'l'),
    (re.compile(r'ee|ea'), 'i'),
    (re.compile(r'ei|ae'), 'a'),
    (re.compile(r'ai'), 'i'),
    (re.compile(r'[yij]'), 'i'),
    (re.compile(r'oo|ou|eu'), 'u'),
    (re.compile(r'[ae]'), 'a'),
    (re.compile(r'[ou]'), 'u'),
    (re.compile(r'f'), 'p'),
    (re.compile(r'h'), ''),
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


def extract_dominant_part(name: str) -> str:
    """Strip non-distinctive corporate/generic terms to isolate the trademark dominant part (요부)."""
    cleaned = _CORP_PAREN_RE.sub(' ', normalize_name(name))
    tokens = re.findall(r'[a-z0-9가-힣]+', latin_fold(cleaned))
    if not tokens:
        return normalize_name(name)
    kept = [tok for tok in tokens if tok not in _GENERIC_TOKENS]
    if not kept or sum(len(t) for t in kept) < 2:
        return ' '.join(tokens)
    return ' '.join(kept)


def hangul_to_phonetic_latin(text: str) -> str:
    """Convert Hangul syllables into pronunciation-oriented Latin with basic Korean assimilation rules."""
    out = []
    chars = list(text)
    for idx, ch in enumerate(chars):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            offset = code - 0xAC00
            cho = offset // 588
            jung = (offset % 588) // 28
            jong = offset % 28
            c_str = _CHOSEONG[cho]
            v_str = _JUNGSEONG[jung]
            j_str = _JONGSEONG[jong]
            # Basic Korean liquid assimilation: ㄴ+ㄹ -> ㄹ+ㄹ (e.g., 신라 -> 실라)
            if jong == 4 and idx + 1 < len(chars):
                nxt = ord(chars[idx + 1])
                if 0xAC00 <= nxt <= 0xD7A3 and (nxt - 0xAC00) // 588 == 5:
                    j_str = 'l'
            # Palatalization: ㄷ/ㅌ + 이 -> 지/치
            if idx + 1 < len(chars) and chars[idx + 1] == '이' and jong in (7, 25):
                j_str = 'ch'
            # Drop epenthetic 'eu' (ㅡ) after loanword consonants (e.g. 스타벅스 -> stabuks, 애플 -> apl)
            if jung == 18 and c_str in ('s', 't', 'k', 'p', 'd', 'b', 'g', 'r'):
                v_str = ''
            out.append(c_str + v_str + j_str)
        else:
            out.append(ch)
    return ''.join(out)


def phonetic_key(text):
    """Fold cross-script (Korean Hangul <-> English <-> ASEAN Latin) consonant/vowel confusions.

    Examples:
        KAFE <-> CAFE, PHARM <-> FARM, 스타벅스 <-> STARBUCKS, 핫와이드 <-> HOTWIDE, 커피 <-> 코피 <-> COFFEE
    """
    folded = latin_fold(normalize_name(text))
    romanized = hangul_to_phonetic_latin(folded)
    cleaned = ''.join(ch for ch in romanized if 'a' <= ch <= 'z' or '0' <= ch <= '9')
    if len(cleaned) < 2:
        return ''
    # Drop trailing silent 'e' in English loanwords (e.g., hotwide -> hotwid, cafe -> caf)
    if len(cleaned) >= 4 and cleaned.endswith('e') and not cleaned.endswith('ee'):
        cleaned = cleaned[:-1]
    key = cleaned
    for pattern, repl in _PHONETIC_SUBS:
        key = pattern.sub(repl, key)
    # Collapse initial a/u vowel difference for English 'o' <-> Korean 'ㅏ' (HOTWIDE <-> 핫와이드)
    if key.startswith('u') and len(key) >= 4:
        key = 'a' + key[1:]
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

    # Dominant-part (요부) exact comparison after stripping corporate/generic modifiers
    q_dom = extract_dominant_part(query)
    n_dom = extract_dominant_part(normalized)
    if q_dom and n_dom and q_dom == n_dom and (q_dom != query or n_dom != normalized):
        return 'dominant-exact', 0.95, None

    # Cross-script phonetic comparison (checks both full name and dominant part)
    q_phones = [k for k in (phonetic_key(query), phonetic_key(q_dom)) if k]
    n_phones = [k for k in (phonetic_key(normalized), phonetic_key(n_dom)) if k]
    if q_phones and n_phones:
        for qp in q_phones:
            for np_ in n_phones:
                if qp == np_:
                    return 'phonetic', 0.94, None
        for form, alias in forms:
            a_phone = phonetic_key(form)
            if a_phone and any(qp == a_phone for qp in q_phones):
                return 'phonetic', 0.92, alias
        best_p = max(ratio(qp, np_) / 100 for qp in q_phones for np_ in n_phones)
        if best_p >= MIN_PHONETIC_SIMILARITY:
            return 'phonetic', round(0.90 * best_p, 4), None

    score = ratio(query, normalized) / 100
    if query in normalized:
        return 'contains', round(max(score, 0.7), 4), None
    if q_dom and n_dom and len(q_dom) >= 3 and (q_dom in n_dom or n_dom in q_dom):
        dom_score = ratio(q_dom, n_dom) / 100
        return 'contains', round(max(dom_score, 0.72), 4), None
    best = ('fuzzy', round(score, 4), None) if score >= MIN_NAME_SIMILARITY else None
    for form, alias in forms:
        alias_score = ratio(query, form) / 100
        if query in form:
            candidate = ('contains', round(max(alias_score, 0.7), 4), alias)
        elif alias_score >= MIN_NAME_SIMILARITY:
            candidate = ('fuzzy', round(alias_score, 4), alias)
        else:
            continue
        if best is None or candidate[1] > best[1]:
            best = candidate
    return best
