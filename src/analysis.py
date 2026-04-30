# cross-era similarity results
import csv
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from clean import clean_text
from cluster import ERA


ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_PATH = PROCESSED_DIR / "chapter_index.csv"
JACCARD_PATH = PROCESSED_DIR / "sim_jaccard.npy"
COSINE_PATH = PROCESSED_DIR / "sim_cosine.npy"
TOP_PAIRS_PATH = PROCESSED_DIR / "cross_era_top_pairs.csv"

TOP_N = 25


def load_rows():
    with INDEX_PATH.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_clean_texts(rows):
    texts = []

    for row in rows:
        path = ROOT / row["path"]
        text = path.read_text(encoding="utf-8", errors="ignore")
        texts.append(clean_text(text))

    return texts


def make_cosine_matrix(texts):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)
    X = vectorizer.fit_transform(texts)
    sim_cosine = cosine_similarity(X).astype(np.float32)
    return sim_cosine


def cross_era_pairs(rows, sim_matrix, n_top):
    pairs = []
    n = len(rows)

    for i in range(n):
        for j in range(i + 1, n):
            era_i = ERA[rows[i]["philosopher"]]
            era_j = ERA[rows[j]["philosopher"]]

            if era_i != era_j:
                pairs.append((sim_matrix[i, j], i, j))

    pairs.sort(reverse=True)
    return pairs[:n_top]


def pair_string(rows, i, j, jaccard_score, cosine_score):
    row_a = rows[i]
    row_b = rows[j]

    return (
        f"{cosine_score:.3f}c {jaccard_score:.4f}j  "
        f"{row_a['philosopher']:<12} {row_a['chapter']}  vs  "
        f"{row_b['philosopher']:<12} {row_b['chapter']}  "
        f"({row_a['work'][:25]} / {row_b['work'][:25]})"
    )


def print_top_pairs(title, rows, pairs, sim_jaccard, sim_cosine):
    print(title)
    for score, i, j in pairs:
        print(pair_string(rows, i, j, sim_jaccard[i, j], sim_cosine[i, j]))


def save_top_pairs(rows, top_cosine, top_jaccard, both_methods, sim_jaccard, sim_cosine):
    with TOP_PAIRS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank_method",
            "rank",
            "cosine",
            "jaccard",
            "phil_a",
            "work_a",
            "chapter_a",
            "phil_b",
            "work_b",
            "chapter_b",
            "both_agree",
        ])

        for rank, pair in enumerate(top_cosine, 1):
            score, i, j = pair
            row_a = rows[i]
            row_b = rows[j]
            writer.writerow([
                "cosine",
                rank,
                f"{sim_cosine[i, j]:.4f}",
                f"{sim_jaccard[i, j]:.5f}",
                row_a["philosopher"],
                row_a["work"],
                row_a["chapter"],
                row_b["philosopher"],
                row_b["work"],
                row_b["chapter"],
                (i, j) in both_methods,
            ])

        for rank, pair in enumerate(top_jaccard, 1):
            score, i, j = pair
            row_a = rows[i]
            row_b = rows[j]
            writer.writerow([
                "jaccard",
                rank,
                f"{sim_cosine[i, j]:.4f}",
                f"{sim_jaccard[i, j]:.5f}",
                row_a["philosopher"],
                row_a["work"],
                row_a["chapter"],
                row_b["philosopher"],
                row_b["work"],
                row_b["chapter"],
                (i, j) in both_methods,
            ])


def main():
    rows = load_rows()
    sim_jaccard = np.load(JACCARD_PATH)

    print("reading and cleaning texts...")
    texts = load_clean_texts(rows)

    print("tfidf + cosine...")
    sim_cosine = make_cosine_matrix(texts)
    np.save(COSINE_PATH, sim_cosine)
    print(f"saved {COSINE_PATH}")

    n = len(rows)
    print(f"\n{n} chapters loaded")

    top_cosine = cross_era_pairs(rows, sim_cosine, TOP_N)
    top_jaccard = cross_era_pairs(rows, sim_jaccard, TOP_N)

    print_top_pairs(f"\n=== top {TOP_N} cross-era by TF-IDF cosine ===", rows, top_cosine, sim_jaccard, sim_cosine)
    print_top_pairs(f"\n=== top {TOP_N} cross-era by shingle jaccard ===", rows, top_jaccard, sim_jaccard, sim_cosine)

    cosine_set = set()
    for score, i, j in top_cosine:
        cosine_set.add((i, j))

    jaccard_set = set()
    for score, i, j in top_jaccard:
        jaccard_set.add((i, j))

    both_methods = cosine_set & jaccard_set
    print(f"\n=== both methods agree ({len(both_methods)} pairs) ===")
    agree_pairs = sorted(both_methods, key=lambda pair: -sim_cosine[pair[0], pair[1]])
    for i, j in agree_pairs:
        print(pair_string(rows, i, j, sim_jaccard[i, j], sim_cosine[i, j]))

    eras = []
    for row in rows:
        eras.append(ERA[row["philosopher"]])

    jaccard_scores = []
    cosine_scores = []
    for i in range(n):
        for j in range(i + 1, n):
            if eras[i] != eras[j]:
                jaccard_scores.append(sim_jaccard[i, j])
                cosine_scores.append(sim_cosine[i, j])

    tau, p_value = kendalltau(jaccard_scores, cosine_scores)
    print(f"\nkendall tau over {len(jaccard_scores)} cross-era pairs: {tau:.4f}  (p={p_value:.2e})")

    save_top_pairs(rows, top_cosine, top_jaccard, both_methods, sim_jaccard, sim_cosine)
    print(f"\nsaved {TOP_PAIRS_PATH}")


if __name__ == "__main__":
    main()
