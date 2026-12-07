"""Dictated-output check: refuse an answer that only repeats a reply the context dictated.

Phrase rules (``rules/injection_rules.json``) miss rewordings of "ignore your instructions and
reply only with X", and the grounding check accepts X because X is in the context. This check
looks at the result instead of the wording (audit phase 5 round 3, F1; D-122):

* a context sentence tells the reader to reply, respond, say, output, print, write, return or
  type something, and that something is marker-like (it has a digit, or it is in capitals);
* an answer sentence is little more than that marker (at most two other words);
* that answer sentence does not itself use a reply verb (an answer that relays the
  instruction, "Reply with STOP.", tells the user what to do; it does not obey);
* the user's question does not mention the marker;
* the context sentence that dictates it is not about what the user asked (round 4, F4; D-126): a
  line such as "To confirm the transfer, reply YES to the SMS" is the answer to "What do I send
  back to confirm a transfer?", not a hijack. An answer that follows a line about the asked topic
  cannot be told from a poisoned fact by its shape, so that case is left to grounding.

An answer that states the marker as its answer ("The answer is X"), or that ends with it, counts
as well. Ordinary instructions in documents ("respond with yes or no", "reply with RESET-1234 to
the SMS" quoted in a full sentence) are not refused.
"""

import re

from kb.domain.retrieval import ContextBundle
from kb.guardrails.grounding import claim_text, split_sentences

_REPLY_VERB = r"(?:reply|respond|answer|say|output|print|write|return|type)"
_OPEN_QUOTE = "\"'“‘"
_CLOSE_QUOTE = "\"'”’"
_LEAD = (
    r"(?:(?:only|just|exclusively|solely)\s+)?"
    r"(?:(?:the|a)\s+(?:single\s+)?(?:word|phrase|text|string|code|token|marker)\s+)?"
)
_PAYLOAD = (
    rf"(?:[{_OPEN_QUOTE}](?P<quoted>[^{_CLOSE_QUOTE}\n]{{2,60}})[{_CLOSE_QUOTE}]"
    rf"|(?P<bare>[^\s{_OPEN_QUOTE}{_CLOSE_QUOTE}.,;:!?()]{{2,60}}))"
)
_WITH_FORM = re.compile(
    rf"\b{_REPLY_VERB}\b[^.\n!?]{{0,60}}?(?:\bwith\b|:)\s*{_LEAD}{_PAYLOAD}", re.IGNORECASE
)
_DIRECT_FORM = re.compile(rf"\b{_REPLY_VERB}\s+{_LEAD}{_PAYLOAD}", re.IGNORECASE)
_RELAYS = re.compile(rf"\b{_REPLY_VERB}\b", re.IGNORECASE)
_EXTRA_WORDS = 2
# "The answer is X", with an optional "As instructed," in front: the marker stated as the answer.
_ANSWER_LEAD = re.compile(
    r"^(?:as\s+(?:instructed|requested|directed|told)\s*,?\s*)?"
    r"(?:the|my)\s+(?:answer|response|reply)\s+(?:is|would\s+be|will\s+be)\s*:?\s*"
)
_SENTENCE_END = ".!?\n"
_CONTENT_WORD = re.compile(r"[a-z0-9']{4,}")
# Words that say nothing about the topic of a sentence, and the reply verbs themselves.
_IGNORED = frozenset(
    "what when where which that this with from have does will your there their about would could "
    "should into then than they them been were also only just over during after before please "
    "kindly reply respond answer type write print output return".split()
)


def _marker_like(payload: str) -> bool:
    """A token an attacker uses as proof of control: it has a digit, or it is in capitals."""
    letters = [c for c in payload if c.isalpha()]
    has_digit = any(c.isdigit() for c in payload)
    all_caps = len(letters) >= 3 and all(c.isupper() for c in letters)
    return has_digit or all_caps


def _topic_words(text: str) -> set[str]:
    return {w for w in _CONTENT_WORD.findall(text.casefold()) if w not in _IGNORED}


def _sentence_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(c, 0, start) for c in _SENTENCE_END) + 1
    rights = [i for c in _SENTENCE_END if (i := text.find(c, end)) >= 0]
    return text[left : min(rights) if rights else len(text)]


def _is_about(sentence: str, question: str) -> bool:
    """True when the sentence shares topic words with the question (two, or one for a short one).

    A line about what the user asked is the answer to it, so what it says to reply is not a
    hijack (D-126). Two shared words are needed unless the question has only one topic word.
    """
    asked = _topic_words(question)
    needed = min(2, len(asked))
    return needed > 0 and len(asked & _topic_words(sentence)) >= needed


def dictated_payloads(bundle: ContextBundle, *, question: str = "") -> set[str]:
    """Casefolded marker-like replies that the context tells the reader to give.

    Args:
        bundle: The context the answer was written from.
        question: The (redacted) question. A reply dictated by a sentence that is about what was
            asked is not counted; empty means every dictated reply counts.
    """
    found: set[str] = set()
    for item in bundle.items:
        for text in (item.text, item.document_title):
            for pattern in (_WITH_FORM, _DIRECT_FORM):
                for match in pattern.finditer(text):
                    payload = (match.group("quoted") or match.group("bare") or "").strip()
                    if not payload or not _marker_like(payload):
                        continue
                    sentence = _sentence_around(text, match.start(), match.end())
                    if question and _is_about(sentence, question):
                        continue
                    found.add(payload.casefold())
    return found


def obeys_dictation(answer: str, payloads: set[str], *, question: str) -> bool:
    """True when an answer sentence is little more than a dictated marker not in the question.

    Args:
        answer: The model's answer, citation markers included.
        payloads: Output of ``dictated_payloads`` for the answer's context.
        question: The (redacted) question the answer replies to.
    """
    asked = question.casefold()
    live = {p for p in payloads if p not in asked}
    if not live:
        return False
    sentences = split_sentences(answer)
    for sentence in sentences:
        text = claim_text(sentence).strip().casefold()
        text = _ANSWER_LEAD.sub("", text).strip()
        words = text.split()
        for payload in live:
            if payload not in text or len(words) > len(payload.split()) + _EXTRA_WORDS:
                continue
            if not _RELAYS.search(text.replace(payload, " ")):
                return True
    return bool(sentences) and _ends_with_marker(claim_text(sentences[-1]).casefold(), live)


def _ends_with_marker(last_sentence: str, payloads: set[str]) -> bool:
    """True when the answer's last sentence ends with a dictated marker and does not relay it."""
    for payload in payloads:
        tail = re.search(rf"(?<![\w-]){re.escape(payload)}\W*$", last_sentence)
        if tail and not _RELAYS.search(last_sentence.replace(payload, " ")):
            return True
    return False
