"""Rule-based safety flagger for Auralis AI.

Deterministic, auditable, stdlib-only. This is the critical safety net:
it must work with zero model or network reliance.

Flag types
----------
critical : term belongs to a phonetically-confusable critical pair
           (e.g. Hypotonie/Hypertonie). ASR may have picked the wrong
           sibling -> physician MUST review.
check    : negation/assertion cue present, or low word confidence.
           Polarity errors and mumbled words hide here.

Run `python flagger.py` to execute the self-tests.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

# --------------------------------------------------------------------------
# Critical phonetic pairs (DE + EN). Each tuple is a confusable family:
# if ANY member appears, flag it -- the ASR may have heard the sibling.
# --------------------------------------------------------------------------
CRITICAL_PAIRS: list[tuple[str, ...]] = [
    ("hypotonie", "hypertonie"),
    ("hypotension", "hypertension"),
    ("hypotone", "hypertone"),
    ("hypoton", "hyperton"),
    ("dysphagie", "dysphasie"),
    ("dysphagia", "dysphasia"),
    ("hypoglykämie", "hyperglykämie"),
    ("hypoglykamie", "hyperglykamie"),  # ASR often drops the umlaut
    ("hypoglycemia", "hyperglycemia"),
    ("hypokaliämie", "hyperkaliämie"),
    ("hypokalzämie", "hyperkalzämie"),
    ("hypothyreose", "hyperthyreose"),
    ("hypothermie", "hyperthermie"),
    ("intrakraniell", "interkraniell"),
    ("intrazerebral", "interzerebral"),
    ("intramuskulär", "intermuskulär"),
    ("intravenös", "intervenös"),
    ("abduktion", "adduktion"),
    ("abduction", "adduction"),
    ("mydriasis", "miosis"),
    ("anurie", "polyurie"),
]

# Generic dangerous prefixes: flag any hypo-/hyper- or inter-/intra- medical
# term even if not in the explicit pair list above.
PREFIX_PATTERN = re.compile(
    r"\b(hypo|hyper|inter|intra)([a-zäöüß]{4,})\b", re.IGNORECASE
)

# Everyday words that carry a critical prefix but are never a hypo/hyper or
# inter/intra confusion risk. Found via dataset evaluation ("intervals" was
# flagged critical in lay patient speech). Lowercase, full-word match.
PREFIX_ALLOWLIST = {
    "interval", "intervals", "interest", "interests", "interesting",
    "interested", "internet", "interview", "interviews", "interior",
    "international", "intervene", "intervened", "intervention",
    "interventions", "interact", "interaction", "interactions",
}

# --------------------------------------------------------------------------
# Negation / assertion cues (DE + EN). Intentionally noisy: better a visible
# flag than a silent polarity error. The grounding pass in note.py resolves
# the actual polarity later.
# --------------------------------------------------------------------------
NEGATION_CUES = [
    # German
    r"\bkein(e|er|em|en|es)?\b",
    r"\bnicht\b",
    r"\bohne\b",
    r"\bausschluss\b",
    r"\bausgeschlossen\b",
    r"\bschließe\b.{0,40}\baus\b",
    r"\bschliesse\b.{0,40}\baus\b",
    r"\bverneint\b",
    r"\bunauffällig\b",
    r"\bnegativ\b",
    # English
    r"\bno\b",
    r"\bnot\b",
    r"\bwithout\b",
    r"\bdenies\b",
    r"\bnegative\b",
    r"\brule[ds]?\s+out\b",
    r"\bexclude[ds]?\b",
]
NEGATION_PATTERNS = [re.compile(p, re.IGNORECASE) for p in NEGATION_CUES]

LOW_CONFIDENCE_THRESHOLD = 0.60


@dataclass
class Flag:
    type: str          # "critical" | "check"
    term: str          # the offending text
    reason: str        # human-readable explanation
    start: int = -1    # char offset in the utterance (-1 = n/a)
    end: int = -1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FlagResult:
    text: str
    flags: list[Flag] = field(default_factory=list)

    @property
    def has_critical(self) -> bool:
        return any(f.type == "critical" for f in self.flags)

    def to_dict(self) -> dict:
        return {"text": self.text, "flags": [f.to_dict() for f in self.flags]}


def _pair_sibling(term: str) -> str | None:
    """Return the confusable sibling(s) of a term, if it is in a pair."""
    t = term.lower()
    for family in CRITICAL_PAIRS:
        if t in family:
            others = [m for m in family if m != t]
            return " / ".join(others)
    return None


def flag_utterance(text: str, words: list[dict] | None = None) -> FlagResult:
    """Flag one utterance.

    text  : transcribed utterance
    words : optional list of {"word": str, "confidence": float} from ASR
    """
    result = FlagResult(text=text)
    lower = text.lower()

    # 1) explicit critical pairs
    seen_spans: set[tuple[int, int]] = set()
    for family in CRITICAL_PAIRS:
        for member in family:
            for m in re.finditer(rf"\b{re.escape(member)}\b", lower):
                span = (m.start(), m.end())
                if span in seen_spans:
                    continue
                seen_spans.add(span)
                sibling = _pair_sibling(member)
                result.flags.append(Flag(
                    type="critical",
                    term=text[m.start():m.end()],
                    reason=f"Verwechslungsgefahr / confusable pair: "
                           f"könnte '{sibling}' sein",
                    start=m.start(), end=m.end(),
                ))

    # 2) generic hypo/hyper + inter/intra prefixes not already caught
    for m in PREFIX_PATTERN.finditer(text):
        if m.group(0).lower() in PREFIX_ALLOWLIST:
            continue
        span = (m.start(), m.end())
        if any(s[0] <= span[0] and span[1] <= s[1] for s in seen_spans):
            continue
        seen_spans.add(span)
        result.flags.append(Flag(
            type="critical",
            term=m.group(0),
            reason=f"Kritisches Präfix '{m.group(1)}-' — Gegenstück prüfen / "
                   f"critical prefix, verify the opposite form",
            start=m.start(), end=m.end(),
        ))

    # 3) negation / assertion cues
    for pat in NEGATION_PATTERNS:
        m = pat.search(text)
        if m:
            result.flags.append(Flag(
                type="check",
                term=m.group(0),
                reason="Negations-/Aussagewort — Polarität prüfen / "
                       "negation cue, verify polarity",
                start=m.start(), end=m.end(),
            ))
            break  # one polarity flag per utterance is enough noise

    # 4) low word confidence
    if words:
        for w in words:
            conf = w.get("confidence", 1.0)
            if conf is not None and conf < LOW_CONFIDENCE_THRESHOLD:
                result.flags.append(Flag(
                    type="check",
                    term=w.get("word", "?").strip(),
                    reason=f"Niedrige ASR-Konfidenz / low confidence "
                           f"({conf:.2f})",
                ))

    return result


# --------------------------------------------------------------------------
# Self-tests — the example error classes this net must catch.
# --------------------------------------------------------------------------
def _run_tests() -> None:
    cases = [
        # (utterance, expect_critical, expect_check, label)
        ("Der Patient hat eine Hypotonie.", True, False,
         "Hypotonie -> critical pair flag"),
        ("Blutdruck zeigt Hypertonie seit Jahren.", True, False,
         "Hypertonie -> critical pair flag"),
        ("Es besteht eine Dysphagie nach dem Schlaganfall.", True, False,
         "Dysphagie/Dysphasie pair"),
        ("Eine intrakranielle Blutung wurde festgestellt.", True, False,
         "intra- prefix critical"),
        ("Eine Hyperglykämie schließe ich aus.", True, True,
         "critical pair + negation cue together"),
        ("Kein Hinweis auf Fraktur.", False, True,
         "negation cue 'kein'"),
        ("Patient denies chest pain.", False, True,
         "EN negation 'denies'"),
        ("We rule out pneumonia.", False, True,
         "EN 'rule out'"),
        ("Der Patient fühlt sich heute wohl.", False, False,
         "clean utterance -> no flags"),
        ("Die Wunde heilt gut.", False, False,
         "clean utterance 2 -> no flags"),
    ]
    failures = 0
    for text, want_crit, want_check, label in cases:
        r = flag_utterance(text)
        got_crit = r.has_critical
        got_check = any(f.type == "check" for f in r.flags)
        ok = (got_crit == want_crit) and (got_check == want_check)
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"[{status}] {label}")
        for f in r.flags:
            print(f"         -> {f.type}: '{f.term}' ({f.reason})")

    # low-confidence path
    r = flag_utterance("Gabe von Metoprolol",
                       words=[{"word": "Metoprolol", "confidence": 0.41}])
    ok = any(f.type == "check" and "Konfidenz" in f.reason for f in r.flags)
    print(f"[{'PASS' if ok else 'FAIL'}] low word confidence -> check flag")
    failures += 0 if ok else 1

    print(f"\n{('ALL TESTS PASSED' if failures == 0 else f'{failures} FAILURES')}")
    raise SystemExit(0 if failures == 0 else 1)


if __name__ == "__main__":
    _run_tests()
