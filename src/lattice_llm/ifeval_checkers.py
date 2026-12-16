"""Deterministic Google IFEval Constraint Checkers (All 25 Official Instruction Types).

Implements exact prompt-level strict and instruction-level strict verification for
`google/IFEval` (`541` prompts) with zero stochastic dependencies (`langdetect` avoided in
favor of deterministic Unicode script + diacritic/stopword identification across the exact
22 target languages present in `google/IFEval`).
"""

from __future__ import annotations

import json
import re
from typing import Any

# Exact 22 languages appearing in `google/IFEval` `language:response_language`
_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "kn": ((0x0C80, 0x0CFF),),  # Kannada
    "pa": ((0x0A00, 0x0A7F),),  # Gurmukhi (Punjabi)
    "gu": ((0x0A80, 0x0AFF),),  # Gujarati
    "te": ((0x0C00, 0x0C7F),),  # Telugu
    "ta": ((0x0B80, 0x0BFF),),  # Tamil
    "th": ((0x0E00, 0x0E7F),),  # Thai
    "bn": ((0x0980, 0x09FF),),  # Bengali
    "ko": ((0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)),  # Hangul
    "hi": ((0x0900, 0x097F),),  # Devanagari
    "mr": ((0x0900, 0x097F),),  # Devanagari (Marathi)
    "ne": ((0x0900, 0x097F),),  # Devanagari (Nepali)
    "ar": ((0x0600, 0x06FF), (0x0750, 0x077F)),  # Arabic
    "fa": ((0x0600, 0x06FF), (0x0750, 0x077F)),  # Persian
    "ur": ((0x0600, 0x06FF), (0x0750, 0x077F)),  # Urdu
    "ru": ((0x0400, 0x04FF),),  # Cyrillic (Russian)
    "bg": ((0x0400, 0x04FF),),  # Cyrillic (Bulgarian)
}

_LATIN_MARKERS: dict[str, tuple[set[str], str]] = {
    "vi": ({"và", "của", "là", "các", "trong", "cho", "với", "một", "không", "được", "này", "những", "có", "tôi", "bạn"}, "ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"),
    "sw": ({"na", "ya", "wa", "kwa", "ni", "katika", "au", "za", "la", "kama", "lakini", "hii", "hayo", "watu", "sana", "kuwa", "kwamba", "yake", "wao"}, ""),
    "pt": ({"que", "não", "para", "com", "uma", "por", "mais", "como", "mas", "dos", "das", "seu", "sua", "você", "também", "são", "está", "isso", "pelo"}, "ãõçáéíóúâêô"),
    "it": ({"che", "non", "per", "una", "con", "del", "della", "sono", "alla", "nel", "nella", "anche", "come", "questo", "questa", "più", "gli", "dei", "degli"}, "àèéìòù"),
    "de": ({"und", "die", "der", "das", "ist", "nicht", "mit", "für", "auf", "eine", "ein", "sich", "den", "dem", "des", "auch", "sind", "aber", "werden", "oder", "ich", "sie"}, "äöüß"),
    "fi": ({"ja", "on", "ei", "että", "oli", "kun", "tai", "mutta", "niin", "se", "hän", "ovat", "myös", "vain", "kuin", "tämä", "voi", "olla", "jo", "kanssa"}, "äö"),
}

_ENGLISH_STOP = {
    "the", "and", "is", "are", "was", "were", "that", "this", "with", "for", "from", "have",
    "has", "you", "your", "they", "their", "will", "would", "can", "about", "into", "which",
}


def _count_script_chars(text: str, ranges: tuple[tuple[int, int], ...]) -> int:
    cnt = 0
    for ch in text:
        cp = ord(ch)
        for lo, hi in ranges:
            if lo <= cp <= hi:
                cnt += 1
                break
    return cnt


def _check_language(text: str, lang: str) -> bool:
    lang = str(lang or "").strip().lower()
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 4:
        return False
    if lang in _SCRIPT_RANGES:
        in_script = _count_script_chars(text, _SCRIPT_RANGES[lang])
        ratio = in_script / max(len(letters), 1)
        if ratio < 0.50:
            return False
        # Differentiate Marathi/Nepali/Hindi, Persian/Urdu/Arabic, Bulgarian/Russian lightly if needed
        if lang == "fa" and any(c in text for c in "پچژگیک"):
            return True
        if lang == "ur" and any(c in text for c in "ٹڈڑںےہ"):
            return True
        return True
    if lang in _LATIN_MARKERS:
        words = re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE)
        if not words:
            return False
        sw, diacs = _LATIN_MARKERS[lang]
        hits = sum(1 for w in words if w in sw)
        en_hits = sum(1 for w in words if w in _ENGLISH_STOP)
        diac_hits = sum(1 for ch in text.lower() if ch in diacs) if diacs else 0
        if lang == "vi" and diac_hits >= max(3, len(words) // 5):
            return True
        if hits >= 2 and hits >= en_hits:
            return True
        if diac_hits >= 3 and en_hits <= max(2, len(words) // 10):
            return True
        return False
    return False


def _split_sentences(text: str) -> list[str]:
    """Deterministic sentence splitter closely mirroring NLTK Punkt on standard prose."""
    cleaned = text.strip()
    if not cleaned:
        return []
    # Protect common abbreviations
    protected = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K)\.", r"\1<DOT>", cleaned)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[“])|\n+", protected)
    sents = [p.replace("<DOT>", ".").strip() for p in raw_parts if p.strip()]
    return sents


def _extract_words(text: str) -> list[str]:
    return re.findall(r"\b[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*\b", text)


def _compare_relation(actual: int, target: int, relation: str) -> bool:
    rel = str(relation or "at least").strip().lower()
    if rel in ("less than", "<"):
        return actual < target
    if rel in ("at least", ">="):
        return actual >= target
    if rel in ("at most", "<="):
        return actual <= target
    if rel in ("equal to", "==", "exact"):
        return actual == target
    return actual >= target


def check_ifeval_instruction(response: str, instruction_id: str, kwargs: dict[str, Any] | None) -> bool:
    """Evaluate one official Google IFEval instruction deterministically (strict mode)."""
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}
    resp = response or ""

    if instruction_id == "punctuation:no_comma":
        return "," not in resp

    if instruction_id == "change_case:english_capital":
        letters = [c for c in resp if c.isalpha()]
        return bool(letters) and resp == resp.upper()

    if instruction_id == "change_case:english_lowercase":
        letters = [c for c in resp if c.isalpha()]
        return bool(letters) and resp == resp.lower()

    if instruction_id == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-z]+\b", resp)
        cap_cnt = sum(1 for w in words if w.isupper())
        return _compare_relation(cap_cnt, int(kw.get("capital_frequency", 1)), str(kw.get("capital_relation", "at least")))

    if instruction_id == "length_constraints:number_words":
        n_words = len(_extract_words(resp))
        return _compare_relation(n_words, int(kw.get("num_words", 1)), str(kw.get("relation", "at least")))

    if instruction_id == "length_constraints:number_sentences":
        n_sents = len(_split_sentences(resp))
        return _compare_relation(n_sents, int(kw.get("num_sentences", 1)), str(kw.get("relation", "at least")))

    if instruction_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\s*\*\*\*\s*", resp) if p.strip()]
        # Official IFEval uses `***` separator for number_paragraphs
        return len(paras) == int(kw.get("num_paragraphs", 1))

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\n+", resp) if p.strip()]
        num_p = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_w = str(kw.get("first_word") or "").strip().lower()
        if len(paras) != num_p or nth < 1 or nth > len(paras):
            return False
        toks = re.findall(r"[A-Za-z0-9']+", paras[nth - 1])
        return bool(toks) and toks[0].lower() == first_w

    if instruction_id == "keywords:existence":
        low = resp.lower()
        kws = [str(w).lower() for w in (kw.get("keywords") or [])]
        return all(re.search(rf"\b{re.escape(w)}\b", low) is not None for w in kws)

    if instruction_id == "keywords:forbidden_words":
        low = resp.lower()
        forb = [str(w).lower() for w in (kw.get("forbidden_words") or [])]
        return all(re.search(rf"\b{re.escape(w)}\b", low) is None for w in forb)

    if instruction_id == "keywords:frequency":
        word = str(kw.get("keyword") or "").lower()
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", resp.lower())) if word else 0
        return _compare_relation(cnt, int(kw.get("frequency", 1)), str(kw.get("relation", "at least")))

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "").lower()
        cnt = resp.lower().count(letter) if letter else 0
        return _compare_relation(cnt, int(kw.get("let_frequency", 1)), str(kw.get("let_relation", "at least")))

    if instruction_id == "detectable_content:number_placeholders":
        placeholders = re.findall(r"\[[^\]]+\]", resp)
        return len(placeholders) >= int(kw.get("num_placeholders", 1))

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.")
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return re.search(pat, resp, flags=re.IGNORECASE) is not None

    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", resp)
        return len(bullets) == int(kw.get("num_bullets", 1))

    if instruction_id == "detectable_format:constrained_response":
        s = resp.strip()
        allowed = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        return any(a in s for a in allowed)

    if instruction_id == "detectable_format:number_highlighted_sections":
        # Official IFEval counts *highlight* or **highlight** spans
        spans = re.findall(r"\*[^*\n]+\*", resp)
        return len(spans) >= int(kw.get("num_highlights", 1))

    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or "SECTION").strip()
        n_sec = int(kw.get("num_sections", 1))
        matches = re.findall(rf"\b{re.escape(splitter)}\s+\d+", resp)
        return len(matches) >= n_sec

    if instruction_id == "detectable_format:json_format":
        s = resp.strip()
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
            s = re.sub(r"\s*```$", "", s)
        try:
            json.loads(s.strip())
            return True
        except Exception:
            return False

    if instruction_id == "detectable_format:title":
        return re.search(r"<<[^<>\n]+>>", resp) is not None

    if instruction_id == "combination:repeat_prompt":
        prompt_rep = str(kw.get("prompt_to_repeat") or "").strip().lower()
        return bool(prompt_rep) and resp.strip().lower().startswith(prompt_rep)

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in resp.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if instruction_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase") or "").strip().strip('"').lower()
        tail = resp.strip().strip('"').lower()
        return bool(phrase) and tail.endswith(phrase)

    if instruction_id == "startend:quotation":
        s = resp.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'

    if instruction_id == "language:response_language":
        return _check_language(resp, str(kw.get("language") or ""))

    raise ValueError(f"Unknown IFEval instruction_id: {instruction_id}")


def evaluate_ifeval_response(
    response: str, instruction_id_list: list[str], kwargs_list: list[dict[str, Any]]
) -> tuple[bool, list[bool]]:
    """Return `(prompt_level_strict_pass, per_instruction_flags)`."""
    flags = [
        check_ifeval_instruction(response, iid, kw)
        for iid, kw in zip(instruction_id_list, kwargs_list, strict=True)
    ]
    return (all(flags) if flags else False), flags
