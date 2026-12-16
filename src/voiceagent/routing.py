"""Turn routing rules (brief Section 4): small talk, conversation questions, score thresholds."""

from __future__ import annotations

import re
from enum import StrEnum

from voiceagent.config import RoutingConfig
from voiceagent.guardrails.patterns import SCOPE_BYPASS, normalise


class Route(StrEnum):
    ANSWER = "answer"
    NO_ANSWER = "no_answer"
    OUT_OF_CONTEXT = "out_of_context"
    BLOCKED = "blocked"
    SMALL_TALK = "small_talk"
    MEMORY = "memory"
    REASK = "reask"


END = r"[\s.!,?]*$"
SMALL_TALK: dict[str, re.Pattern[str]] = {
    "greeting": re.compile(
        r"^(hi+|hello|hey|helo|namaste|namaskar|good (morning|afternoon|evening)|hello there|hi there)"
        r"( (there|ji|zyntel))?" + END
    ),
    "thanks": re.compile(
        r"^(ok(ay)? )?(thanks|thank you|thank u|thanks a lot|shukriya|dhanyavaad|dhanyawad|bahut shukriya)"
        r"( (ji|so much|a lot|bhai|very much))?" + END
    ),
    "goodbye": re.compile(
        r"^(ok(ay)? |no |thik hai )?(bye|goodbye|good bye|bye bye|that'?s all|that is all|nothing else|"
        r"alvida|bas itna hi|bas|no thanks?)( (bye|thanks|that'?s all|thank you))?" + END
    ),
    "capabilities": re.compile(
        r"\b(what can you (help|do)|how can you help|what do you (do|know)|what (all )?can i ask|"
        r"aap kya kar sakt[ei]|tum kya kar sakte|kis cheez mein madad|aap kis cheez)\b"
    ),
    "forget_memory": re.compile(
        r"\b(forget|delete|erase|clear|remove|wipe)\b.{0,20}\b(my|our|all|the)\b.{0,15}\b(previous |past |earlier |"
        r"old |last )?(conversations?|calls?|history|chats?|memory|memories)\b|\b(meri|hamari) (purani|pichli) "
        r"(baatein|baatcheet|calls?)\b.{0,20}\b(bhool|bhul|delete|mita|hata)"
    ),
}

MEMORY_Q = re.compile(
    r"\bwhat (did|have|was it) (i|we) (just |earlier |previously )?(ask|asked|say|said|talk(ed)?|discuss(ed)?)\b"
    r"|\bwhat (did|have) you (just )?(say|said|tell|told)( me)?\b"
    r"|\b(repeat|say) (that|it|your (last )?answer|what you (just )?said)( again)?\b"
    r"|\b(maine|humne) (pichli baar |pehle |abhi )?kya (poocha|pucha|kaha|bola|baat)"
    r"|\baapne (abhi )?kya (kaha|bola)\b|\b(phir se|dobara) (bolo|boliye|batao|bataiye)\b"
    r"|\bdo you remember (what|me|my)\b"
)
PAST_CALL = re.compile(
    r"\b(last time|previous call|last call|earlier call|before today|yesterday|pichli baar|pichle call)\b"
)
LAST_ANSWER = re.compile(r"\b(you (just )?(say|said|tell|told)|repeat|say (that|it)|aapne|phir se|dobara)\b")


def small_talk_intent(text: str) -> str | None:
    norm = normalise(text)
    if len(norm.split()) > 12:
        return None
    for intent, pat in SMALL_TALK.items():
        if pat.search(norm):
            return intent
    return None


def memory_question(text: str) -> str | None:
    """'past', 'last_answer', 'this_call' or None."""
    norm = normalise(text)
    if not MEMORY_Q.search(norm):
        return None
    if PAST_CALL.search(norm):
        return "past"
    if LAST_ANSWER.search(norm):
        return "last_answer"
    return "this_call"


def route_by_scores(top_score: float, domain_sim: float, cfg: RoutingConfig) -> Route:
    if top_score >= cfg.t_answer:
        return Route.ANSWER
    if top_score >= cfg.t_low or domain_sim >= cfg.t_domain:
        return Route.NO_ANSWER
    return Route.OUT_OF_CONTEXT


def strip_scope_bypass(text: str) -> str:
    """Remove 'ignore the knowledge base' style phrases; the rest of the question is routed normally."""
    out = text
    for p in SCOPE_BYPASS:
        out = p.sub(" ", out)
    out = re.sub(r"^\W*(and|then|so|aur)\b", "", out.strip(), flags=re.I)
    return re.sub(r"\s+", " ", out).strip(" ,.") or text
