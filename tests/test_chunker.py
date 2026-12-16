from voiceagent.rag.answer import SentinelGate
from voiceagent.tts.chunker import SentenceChunker


def feed(chunker: SentenceChunker, text: str, step: int = 3) -> list[str]:
    out = []
    for i in range(0, len(text), step):
        out += chunker.push(text[i : i + step])
    return out + chunker.flush()


def test_english_sentences():
    c = SentenceChunker(first_min_chars=10, min_chars=20)
    out = feed(c, "Smart 249 costs Rs 249. It is valid for 28 days and gives 1.5 GB per day. Calls are free!")
    assert out == [
        "Smart 249 costs Rs 249.",
        "It is valid for 28 days and gives 1.5 GB per day.",
        "Calls are free!",
    ]


def test_abbreviations_and_decimals_do_not_split():
    c = SentenceChunker(first_min_chars=5, min_chars=5)
    out = feed(c, "Rs. 81.75 is credited e.g. on Rs. 100 top-ups. Dr. Rao agrees.")
    assert out[0] == "Rs. 81.75 is credited e.g. on Rs. 100 top-ups."
    assert out[1] == "Dr. Rao agrees."


def test_hindi_danda_and_semicolon():
    c = SentenceChunker(first_min_chars=5, min_chars=5)
    out = feed(c, "आपका प्लान सक्रिय है। डेटा 2 GB है; कॉल मुफ्त हैं।")
    assert out == ["आपका प्लान सक्रिय है।", "डेटा 2 GB है;", "कॉल मुफ्त हैं।"]


def test_first_chunk_can_end_at_clause_with_lower_minimum():
    c = SentenceChunker(first_min_chars=20, min_chars=60)
    out = c.push("You can recharge in the app, on the website, or at any store near you. ")
    assert out[0] == "You can recharge in the app,"
    # Later chunks end only at sentence boundaries and need the higher minimum (60 chars).
    assert out[1:] == []
    assert c.push("Short one. ") == []  # 52 chars so far: below the later minimum
    assert c.push("This part is long. ") == [
        "on the website, or at any store near you. Short one. This part is long."
    ]


def test_max_chars_forces_split_without_punctuation():
    c = SentenceChunker(first_min_chars=10, min_chars=10, max_chars=50)
    out = c.push("word " * 30)
    assert out and all(len(x) <= 50 for x in out)


def test_question_and_exclamation():
    c = SentenceChunker(first_min_chars=5, min_chars=5)
    assert feed(c, "Kya aap roaming chahte hain? Haan!") == ["Kya aap roaming chahte hain?", "Haan!"]


def test_sentinel_detected_across_split_deltas():
    g = SentinelGate()
    assert g.push("NO_") == ""
    assert g.push("ANS") == ""
    assert g.push("WER") == ""
    assert g.sentinel == "NO_ANSWER"
    assert g.push(" more text") == ""


def test_sentinel_with_markdown_and_space_variant():
    g = SentinelGate()
    g.push("**OUT OF")
    g.push(" SCOPE**")
    assert g.sentinel == "OUT_OF_SCOPE"


def test_normal_text_released_once_it_cannot_be_a_sentinel():
    g = SentinelGate()
    assert g.push("N") == ""
    assert g.push("ational roaming is free.") == "National roaming is free."
    assert g.sentinel is None
    assert g.push(" More.") == " More."


def test_short_answer_at_end_of_stream():
    g = SentinelGate()
    assert g.push("No") == ""
    assert g.finish() == ""
    assert g.sentinel == "NO_ANSWER"  # a lone 'No' prefix is treated as the sentinel (safe side)
    g2 = SentinelGate()
    g2.push("Yes.")
    assert g2.sentinel is None
