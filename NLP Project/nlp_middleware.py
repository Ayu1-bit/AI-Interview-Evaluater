"""
NLP Middleware — Real-time analysis of candidate responses.

Performs:
  1. Sentiment Analysis (TextBlob polarity + subjectivity)
  2. Keyword / Entity Extraction (spaCy NER + noun chunks)
  3. Filler Word Detection (um, uh, like, you know, etc.)
  4. Grammar & Fluency Scoring
  5. Response Confidence Score
  6. Readability Metrics (avg sentence length, word count)
"""

import re
import spacy
from textblob import TextBlob

# Lazy-load spaCy English model (avoids slow startup)
_nlp = None

def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp

# ── Filler Words List ──────────────────────────────────────────────────────────
FILLER_WORDS = {
    "um", "uh", "umm", "uhh", "er", "ah", "hmm", "hm",
    "like", "basically", "actually", "literally", "honestly",
    "you know", "i mean", "sort of", "kind of", "right",
    "so yeah", "i guess", "well", "anyway", "obviously",
}

# ── Technical Keywords (bonus scoring) ─────────────────────────────────────────
TECH_KEYWORDS = {
    "algorithm", "api", "architecture", "aws", "backend", "ci/cd",
    "cloud", "container", "database", "debugging", "deployment",
    "devops", "docker", "frontend", "git", "http", "kubernetes",
    "microservice", "ml", "optimization", "pipeline", "python",
    "react", "rest", "scalable", "sql", "testing", "typescript",
}


def analyze_response(text: str) -> dict:
    """
    Run all NLP analyses on a candidate's response text.
    Returns a dict with all metrics.
    """
    if not text or not text.strip():
        return _empty_result()

    doc = _get_nlp()(text)
    blob = TextBlob(text)

    # 1. Sentiment Analysis
    sentiment = _analyze_sentiment(blob)

    # 2. Keyword & Entity Extraction
    keywords = _extract_keywords(doc)

    # 3. Filler Word Detection
    fillers = _detect_fillers(text)

    # 4. Readability & Fluency
    readability = _analyze_readability(doc, text)

    # 5. Confidence Score (composite)
    confidence = _calculate_confidence(sentiment, fillers, readability, keywords)

    return {
        "sentiment": sentiment,
        "keywords": keywords,
        "fillers": fillers,
        "readability": readability,
        "confidence_score": confidence,
        "word_count": len([t for t in doc if not t.is_punct and not t.is_space]),
        "sentence_count": len(list(doc.sents)),
    }


def _empty_result() -> dict:
    return {
        "sentiment": {"polarity": 0, "subjectivity": 0, "label": "neutral"},
        "keywords": {"entities": [], "noun_phrases": [], "tech_terms": []},
        "fillers": {"count": 0, "percentage": 0, "found": []},
        "readability": {"avg_sentence_length": 0, "vocabulary_richness": 0, "grade": "N/A"},
        "confidence_score": 0,
        "word_count": 0,
        "sentence_count": 0,
    }


# ── 1. Sentiment ──────────────────────────────────────────────────────────────

def _analyze_sentiment(blob: TextBlob) -> dict:
    sentiment = blob.sentiment
    polarity = round(sentiment.polarity, 3)      # type: ignore[union-attr]  # -1 to +1
    subjectivity = round(sentiment.subjectivity, 3)  # type: ignore[union-attr]  # 0 to 1

    if polarity > 0.2:
        label = "positive"
    elif polarity < -0.2:
        label = "negative"
    else:
        label = "neutral"

    return {
        "polarity": polarity,
        "subjectivity": subjectivity,
        "label": label,
    }


# ── 2. Keywords & Entities ────────────────────────────────────────────────────

def _extract_keywords(doc) -> dict:
    # Named entities
    entities = []
    for ent in doc.ents:
        entities.append({"text": ent.text, "label": ent.label_})
    # Deduplicate
    seen = set()
    unique_entities = []
    for e in entities:
        key = e["text"].lower()
        if key not in seen:
            seen.add(key)
            unique_entities.append(e)

    # Noun phrases (top 8)
    noun_phrases = list(set(
        chunk.text.strip().lower()
        for chunk in doc.noun_chunks
        if len(chunk.text.strip()) > 2
    ))[:8]

    # Technical terms found
    words_lower = set(token.text.lower() for token in doc)
    tech_terms = sorted(words_lower & TECH_KEYWORDS)

    return {
        "entities": unique_entities[:10],
        "noun_phrases": noun_phrases,
        "tech_terms": tech_terms,
    }


# ── 3. Filler Words ──────────────────────────────────────────────────────────

def _detect_fillers(text: str) -> dict:
    text_lower = text.lower()
    words = text_lower.split()
    total_words = max(len(words), 1)

    found = []
    count = 0

    # Check multi-word fillers first
    for filler in FILLER_WORDS:
        if " " in filler:
            occurrences = text_lower.count(filler)
            if occurrences > 0:
                found.append({"word": filler, "count": occurrences})
                count += occurrences

    # Single-word fillers
    for word in words:
        clean = re.sub(r"[^a-z]", "", word)
        if clean in FILLER_WORDS and " " not in clean:
            existing = next((f for f in found if f["word"] == clean), None)
            if existing:
                existing["count"] += 1
            else:
                found.append({"word": clean, "count": 1})
            count += 1

    percentage = round((count / total_words) * 100, 1)

    return {
        "count": count,
        "percentage": percentage,
        "found": found[:10],
    }


# ── 4. Readability ───────────────────────────────────────────────────────────

def _analyze_readability(doc, text: str) -> dict:
    sentences = list(doc.sents)
    num_sentences = max(len(sentences), 1)

    words = [t for t in doc if not t.is_punct and not t.is_space]
    num_words = max(len(words), 1)

    avg_sent_len = round(num_words / num_sentences, 1)

    # Vocabulary richness (unique words / total words)
    unique_words = set(t.text.lower() for t in words)
    vocab_richness = round(len(unique_words) / num_words, 2)

    # Simple grade
    if avg_sent_len > 25:
        grade = "Complex"
    elif avg_sent_len > 15:
        grade = "Clear"
    elif avg_sent_len > 8:
        grade = "Concise"
    else:
        grade = "Brief"

    return {
        "avg_sentence_length": avg_sent_len,
        "vocabulary_richness": vocab_richness,
        "grade": grade,
    }


# ── 5. Confidence Score ─────────────────────────────────────────────────────

def _calculate_confidence(sentiment: dict, fillers: dict, readability: dict, keywords: dict) -> int:
    """Composite confidence score 0–100."""
    score = 50  # baseline

    # Positive sentiment → +10, negative → -10
    if sentiment["label"] == "positive":
        score += 10
    elif sentiment["label"] == "negative":
        score -= 10

    # Low filler % is good
    filler_pct = fillers["percentage"]
    if filler_pct < 2:
        score += 15
    elif filler_pct < 5:
        score += 8
    elif filler_pct < 10:
        score -= 5
    else:
        score -= 15

    # Good readability
    grade = readability["grade"]
    if grade == "Clear":
        score += 12
    elif grade == "Concise":
        score += 8
    elif grade == "Complex":
        score -= 5
    elif grade == "Brief":
        score -= 8

    # Vocabulary richness bonus
    if readability["vocabulary_richness"] > 0.6:
        score += 8
    elif readability["vocabulary_richness"] > 0.4:
        score += 4

    # Technical terms bonus
    tech_count = len(keywords.get("tech_terms", []))
    score += min(tech_count * 3, 12)

    # Named entities bonus (shows specific knowledge)
    entity_count = len(keywords.get("entities", []))
    score += min(entity_count * 2, 8)

    return max(0, min(100, score))
