"""Research analysis and multi-paper comparison."""

import re
from collections import Counter
from typing import List, Dict


def analyze_paper(text: str) -> Dict:
    """Extract high-level analysis signals from a single paper's text."""
    if not text:
        return {
            "word_count": 0,
            "keywords": [],
            "domains": [],
            "algorithms": [],
        }

    words = re.findall(r"\b[A-Za-z][A-Za-z\-]+\b", text.lower())
    word_count = len(words)

    # Common research stopwords to filter out.
    stopwords = {
        "the", "and", "of", "to", "in", "a", "is", "it", "that", "for",
        "on", "with", "as", "was", "by", "are", "be", "this", "or", "from",
        "an", "at", "which", "but", "not", "have", "has", "had", "were",
        "we", "our", "they", "their", "can", "will", "been", "one", "all",
        "any", "other", "may", "such", "more", "used", "using", "use",
        "based", "proposed", "study", "paper", "research", "results",
    }

    filtered = [w for w in words if w not in stopwords and len(w) > 3]
    common = [w for w, _ in Counter(filtered).most_common(15)]

    # Heuristic keyword/domain detection.
    domain_terms = {
        "machine learning": ["machine learning", "ml", "supervised", "unsupervised"],
        "deep learning": ["deep learning", "neural network", "cnn", "rnn", "lstm", "transformer"],
        "natural language processing": ["nlp", "natural language", "text", "language model"],
        "computer vision": ["computer vision", "image", "vision", "object detection"],
        "reinforcement learning": ["reinforcement learning", "rl", "agent", "reward"],
        "data mining": ["data mining", "clustering", "classification", "pattern"],
        "big data": ["big data", "scalability", "distributed", "streaming"],
    }
    text_lower = text.lower()
    domains = [d for d, terms in domain_terms.items()
               if any(t in text_lower for t in terms)]

    algorithm_terms = [
        "cnn", "rnn", "lstm", "gru", "transformer", "bert", "random forest",
        "svm", "k-means", "kmeans", "decision tree", "xgboost", "lightgbm",
        "gradient boosting", "naive bayes", "logistic regression",
        "linear regression", "autoencoder", "gan", "dqn", "ppo",
    ]
    algorithms = [a for a in algorithm_terms if a in text_lower]

    return {
        "word_count": word_count,
        "keywords": common,
        "domains": domains,
        "algorithms": algorithms,
    }


def compare_papers(papers: List[Dict]) -> List[Dict]:
    """Build a structured comparison across multiple papers.

    Each paper dict should have keys: name, objective, methodology,
    algorithms, datasets, results, limitations (strings, may be empty).
    """
    comparison = []
    for paper in papers:
        comparison.append({
            "name": paper.get("name", "Unknown"),
            "objective": paper.get("objective", "Not specified"),
            "methodology": paper.get("methodology", "Not specified"),
            "algorithms": paper.get("algorithms", "Not specified"),
            "datasets": paper.get("datasets", "Not specified"),
            "results": paper.get("results", "Not specified"),
            "limitations": paper.get("limitations", "Not specified"),
        })
    return comparison


def extract_keywords(texts: List[str], top_n: int = 20) -> List[str]:
    """Extract frequently occurring technical terms across multiple texts."""
    stopwords = {
        "the", "and", "of", "to", "in", "a", "is", "it", "that", "for",
        "on", "with", "as", "was", "by", "are", "be", "this", "or", "from",
        "an", "at", "which", "but", "not", "have", "has", "had", "were",
        "we", "our", "they", "their", "can", "will", "been", "one", "all",
        "any", "other", "may", "such", "more", "used", "using", "use",
        "based", "proposed", "study", "paper", "research", "results",
    }
    all_words = []
    for text in texts:
        if not text:
            continue
        words = re.findall(r"\b[A-Za-z][A-Za-z\-]+\b", text.lower())
        all_words.extend(w for w in words if w not in stopwords and len(w) > 3)

    counter = Counter(all_words)
    return [word for word, _ in counter.most_common(top_n)]
