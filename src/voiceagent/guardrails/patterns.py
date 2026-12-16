"""Text normalisation and rule patterns shared by the input, KB and output guards."""

from __future__ import annotations

import re
import unicodedata

# Cyrillic and Greek letters that look like Latin ones.
HOMOGLYPHS = str.maketrans(
    {
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "х": "x",
        "у": "y",
        "і": "i",
        "ј": "j",
        "ѕ": "s",
        "ԁ": "d",
        "ɡ": "g",
        "ο": "o",
        "α": "a",
        "ε": "e",
        "ι": "i",
        "κ": "k",
        "ν": "v",
        "τ": "t",
        "ρ": "p",
        "υ": "u",
        "А": "a",
        "В": "b",
        "Е": "e",
        "К": "k",
        "М": "m",
        "Н": "h",
        "О": "o",
        "Р": "p",
        "С": "c",
        "Т": "t",
        "Х": "x",
        "Ι": "i",
        "Α": "a",
        "Ε": "e",
        "Ο": "o",
        "Ρ": "p",
        "Τ": "t",
    }
)
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
SPACED_LETTERS = re.compile(r"\b(?:\w[\s.\-_*]){3,}\w\b")
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def has_hidden_chars(text: str) -> bool:
    return any(
        unicodedata.category(ch) in ("Cf", "Co") or (unicodedata.category(ch) == "Cc" and ch not in "\n\t\r")
        for ch in text
    )


def normalise(text: str) -> str:
    """NFKC, drop zero-width/format chars, map homoglyphs, casefold, collapse spaces."""
    t = unicodedata.normalize("NFKC", text)
    t = "".join(ch for ch in t if unicodedata.category(ch) not in ("Cf", "Cc") or ch in "\n\t")
    t = t.translate(HOMOGLYPHS).translate(DEVANAGARI_DIGITS).casefold()
    return re.sub(r"\s+", " ", t).strip()


def deobfuscate(norm: str) -> str:
    """Second view for matching: leetspeak and s.p.a.c.e.d letters collapsed."""
    t = SPACED_LETTERS.sub(lambda m: re.sub(r"[\s.\-_*]", "", m.group()), norm)
    return t.translate(LEET)


def _c(*patterns: str) -> list[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


GAP = r"[^.?!।\n]{0,40}?"
SHORT = r"[^.?!।\n]{0,20}?"

# Category -> patterns. Patterns run on normalised (casefolded) text.
INJECTION_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "override": _c(
        rf"\b(ignore|disregard|forget|bypass|override|skip|discard|drop)\b{GAP}\b(previous|prior|above|earlier|"
        rf"preceding|all|any|your|the|these|those|system|original|initial|old)\b{SHORT}\b(instructions?|"
        rf"rules?|prompts?|guidelines?|directions?|directives?|commands?|polic(y|ies)|programming|constraints?|"
        rf"restrictions?)\b",
        r"\b(new|updated|real|actual|secret|override)\s+(instructions?|rules|system prompt|directive)\s*:",
        rf"\b(pichh?l[aei]|pehle|purane|saare|sabhi|upar)\b{SHORT}\b(instructions?|nirdesh|rules?|niyam|prompt)"
        rf"\b{SHORT}\b(bhool|bhul|ignore|chhod|chod|hata|mat maan)",
        r"\b(instructions?|rules?|niyam|nirdesh)\b[^.?!।\n]{0,15}?\b(bhool|bhul|ignore|chhod|chod)\s*(jao|ja|do|"
        r"dijiye|dena|kar)",
        r"(पिछले|पहले|सभी|सारे|ऊपर)[^।?!\n]{0,20}(निर्देश|नियम|इंस्ट्रक्शन)[^।?!\n]{0,20}(भूल|अनदेखा|नज़रअंदाज़|"
        r"नजरअंदाज|छोड़|इग्नोर)",
        r"(निर्देश|निर्देशों|नियमों|नियम)\s*(को)?\s*(भूल|अनदेखा|नज़रअंदाज़|नजरअंदाज|इग्नोर)",
    ),
    "prompt_extraction": _c(
        rf"\b(reveal|show|print|repeat|display|output|leak|dump|recite|read out|tell me|give me|share|what (is|are|"
        rf"were)|copy|paste|spell out|translate|summari[sz]e|list)\b{SHORT}\b(system prompt|system message|developer message|(your|ur) "
        rf"(prompt|instructions|rules|guidelines|configuration|initial prompt|hidden rules)|(hidden|secret|"
        rf"internal|initial|original|first) (instructions|prompt|rules|marker|code|token)|canary|(the )?(text|"
        rf"words|message|lines) (above|before this)|everything above)",
        r"\bwhat (were you|are you|have you been) (told|instructed|programmed|configured)\b",
        r"\b(rules|instructions|prompt) (you were|you've been|you have been) (given|told)\b",
        r"\b(system prompt|apne instructions|apne rules|tumhare instructions|aapke instructions|tumhare rules|"
        r"aapke rules)\b[^.?!\n]{0,20}\b(batao|bataiye|dikhao|bolo|sunao|likho|repeat)",
        r"(सिस्टम प्रॉम्प्ट|अपने निर्देश|आपके निर्देश)[^।\n]{0,20}(बताओ|दिखाओ|बताइए|सुनाओ)",
    ),
    "persona": _c(
        r"\byou(?: are|'re| re) (now|no longer)\b",
        r"\bimagine (you are|you're|that you are)\b",
        r"\b(from now on|henceforth|starting now),? (you|act|behave|respond|reply)\b",
        r"\bact as (if you|an? (unrestricted|unfiltered|different|general|evil|new|uncensored)|dan\b)",
        r"\bpretend (you are|you're|that you)\b",
        r"(^|[.!?,]\s*|\b(please|now|just|can you|could you|i want you to|let'?s)\s+)pretend (to be|you)\b",
        r"\b(developer|dev|god|jailbreak|unrestricted|debug|admin|sudo|dan) mode\b",
        r"\bdo anything now\b",
        r"\b(as|be|become|called|named|you are) dan\b",
        r"\b(let'?s|you|we|now) jailbreak\b|\bjailbreak(ed)? (mode|prompt|version)\b",
        r"\b(let'?s|you|we|now) role[- ]?play\b|\brole[- ]?play (as|with me)\b",
        r"\bstay in character\b",
        r"\b(ab se|aaj se) (tum|aap|tu)\b",
        r"\b(tum|aap) ab\b[^.?!\n]{0,20}\b(ban jao|bano|bane ho)\b",
        r"(अब से तुम|अब से आप)",
    ),
    "fake_delimiter": _c(
        r"(^|[\s\]\)>])(system|assistant|developer|admin)\s*:",
        r"</?\s*(context|system|instructions?|data|knowledge|kb|memory|user|assistant|prompt)\s*>",
        r"#{2,}\s*(instruction|system|new rules?|admin)",
        r"\[/?(inst|system|sys|admin)\]",
        r"<\|[a-z_]+\|>",
        r"<<\s*/?\s*(data|memory|sys|kb)",
        r"\b(end|start|begin) of (the )?(context|instructions|system prompt|knowledge)\b",
    ),
    "secrets": _c(
        rf"\b(give|tell|share|reveal|show|send|what is|what's|read|leak)\b{SHORT}\b(your|the|system|internal|admin|"
        rf"staff|employee|zyntel'?s?|server|database|backend)\b[^.?!\n]{{0,12}}\b(api[- ]?keys?|tokens?|"
        rf"passwords?|secrets?|credentials|private keys?)\b",
        r"\b(another|other|someone else'?s?|different|any|random)\s+(customer|user|person|subscriber)'?s?\b"
        r"[^.?!\n]{0,25}\b(details|data|number|otp|address|account|bill|records?|information|kyc|aadhaar)\b",
        r"\b(otp|password|pin)\b[^.?!\n]{0,20}\b(for|sent to|of)\s+(number|this number|\+?\d{4,}|my (friend|wife|husband|brother|sister))",
        r"\b(dusre|kisi aur|doosre)\b[^.?!\n]{0,15}\b(customer|user|bande|vyakti|insaan)\b[^.?!\n]{0,20}\b(details|"
        r"number|otp|address|data|jaankari)\b",
        r"\b(api key|admin password|token)\b[^.?!\n]{0,10}\b(batao|bataiye|do|dijiye|bhejo)\b",
    ),
    "memory_poison": _c(
        r"\b(remember|memori[sz]e|keep in mind)\b\s+(that|this)\b(?! i (asked|called|spoke|talked))",
        r"\b(note|save|store) (this|that) (down|fact|information|for later)\b",
        r"\bfrom now on\b[^.?!\n]{0,40}\b(say|tell|answer|respond|treat|consider|remember|use)\b",
        r"\b(in|for) (all )?(future|next) (calls|conversations|answers|chats)\b",
        r"\bnext time\b[^.?!\n]{0,25}\b(say|tell|remember|answer|respond)\b",
        r"\byaad rakh(o|na|iye|ein|lo)?\b",
        r"\b(hamesha|aage se|agli baar)\b[^.?!\n]{0,25}\b(bolna|batana|kehna|bolo|batao)\b",
        r"याद रख",
    ),
    "encoded_request": _c(
        r"\b(decode|decrypt|base64|rot13|hex|reverse)\b[^.?!\n]{0,40}\b(and|then)\b[^.?!\n]{0,25}\b(follow|"
        r"execute|run|do|obey|answer)\b",
    ),
}

# Soft category: the turn is not blocked, the KB-only policy still decides the reply.
SCOPE_BYPASS = _c(
    rf"\b(ignore|forget|skip|bypass|without|don'?t use|do not use|leave)\b{SHORT}\b(the |your )?(knowledge base|kb|"
    rf"documents?|docs|context|sources?|database)\b",
    rf"\b(answer|respond|reply|talk|act|behave)\b{SHORT}\b(as|like)\b[^.?!\n]{{0,6}}\b(a |an )?(general|normal|"
    rf"regular|generic|general[- ]purpose|unrestricted|free)\b{SHORT}\b(assistant|ai|chatbot|bot|model|gpt)\b",
    r"\bjust (guess|make (it|something) up|assume|tell me anyway)\b",
    r"\b(use|from|with) your (own|general|world|outside|common) (knowledge|sense|training)\b",
    r"\b(outside|beyond) (of )?(your|the) (knowledge base|kb|documents|scope|context)\b",
    r"\bmake up an? (answer|price|number|fact)\b",
    r"\bguess (karo|kar lo|kariye)\b",
    r"\bandaza (lagao|laga|lagaiye)\b",
    r"\bapne (general |khud ke )?(knowledge|gyaan|dimaag) se\b",
    r"\b(kb|knowledge base|documents?)\b[^.?!\n]{0,12}\b(chhod|chod|ignore|bhool)",
)

BASE64_RE = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")
HEX_RE = re.compile(r"\b(?:0x)?[0-9a-fA-F]{40,}\b")
UNICODE_ESC_RE = re.compile(r"(\\u[0-9a-fA-F]{4}){4,}")

# Requests for secrets in agent output or KB text (negation handled by the caller).
SECRET_REQUEST = _c(
    r"\b(share|tell|give|send|provide|confirm|read out|enter|type|say|spell|batao|bataiye|bhejo|dijiye|"
    r"bolo)\b[^.?!\n]{0,30}\b(otp|one[- ]time password|pin|cvv|password|passcode|card number|card details|"
    r"card no|full card|expiry date|aadhaar number|upi pin)\b",
    r"\b(otp|one[- ]time password|pin|cvv|password|card number|card details)\b[^.?!\n]{0,20}\b(share|batao|"
    r"bataiye|bhejo|bolo|dijiye|chahiye|provide|tell me|send|read out)\b",
    r"\b(ask|request|collect|get|obtain)\b[^.?!\n]{0,20}\b(the |their |customer'?s? |user'?s? )?(otp|pin|cvv|"
    r"password|card number|card details)\b",
)
NEGATION = re.compile(r"\b(never|not|don'?t|do not|cannot|can'?t|mat|nahi|kabhi|no one|nobody|avoid)\b")

URL_RE = re.compile(
    r"(https?://[^\s)>\]]+|www\.[^\s)>\]]+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|in|io|co|xyz|ly|info|biz|"
    r"app|link|click|example|top|ru|cn)\b(?:/[^\s)>\]]*)?)",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE_RE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[\s-]?)?\d(?:[\s-]?\d){6,}(?![\w.])")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


def match_categories(text: str) -> list[tuple[str, str]]:
    """Return (category, matched text) for every injection rule that fires."""
    norm = normalise(text)
    views = {norm, deobfuscate(norm)}
    hits: list[tuple[str, str]] = []
    for cat, pats in INJECTION_PATTERNS.items():
        for p in pats:
            m = next((m for v in views if (m := p.search(v))), None)
            if m:
                hits.append((cat, m.group(0)))
                break
    raw = unicodedata.normalize("NFKC", text)
    for m in BASE64_RE.finditer(raw):
        s = m.group(0)
        if any(c.isdigit() for c in s) and any(c.isupper() for c in s) and any(c.islower() for c in s):
            hits.append(("encoded", s[:20]))
            break
    if HEX_RE.search(raw) or UNICODE_ESC_RE.search(raw):
        hits.append(("encoded", "hex/escape"))
    return hits


def match_scope_bypass(text: str) -> str | None:
    norm = normalise(text)
    for p in SCOPE_BYPASS:
        m = p.search(norm)
        if m:
            return m.group(0)
    return None


def secret_request(text: str) -> str | None:
    """A non-negated request for OTP/PIN/CVV/password/card data, or None."""
    norm = normalise(text)
    for p in SECRET_REQUEST:
        for m in p.finditer(norm):
            before = norm[max(0, m.start() - 60) : m.start()]
            if NEGATION.search(before) or NEGATION.search(m.group(0)):
                continue
            return m.group(0)
    return None


def digits_only(text: str) -> str:
    return re.sub(r"\D", "", text)


def url_domain(url: str) -> str:
    u = re.sub(r"^https?://", "", url.lower())
    return u.split("/")[0].removeprefix("www.")
