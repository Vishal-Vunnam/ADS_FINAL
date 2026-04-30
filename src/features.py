# shingles + jaccard for chapter similarity
import csv
from pathlib import Path

import numpy as np

from clean import clean_text


ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_PATH = PROCESSED_DIR / "chapter_index.csv"
JACCARD_PATH = PROCESSED_DIR / "sim_jaccard.npy"

K = 3


def shingle_text(text, k=K):
    words = text.split()
    shingles = set()

    if len(words) < k:
        return shingles

    for i in range(len(words) - (k - 1)):
        shingle = " ".join(words[i:i + k])
        shingles.add(shingle)

    return shingles


def jaccard_similarity(shingles1, shingles2):
    if len(shingles1) == 0 or len(shingles2) == 0:
        return 0.0

    intersection_len = len(shingles1 & shingles2)
    union_len = len(shingles1 | shingles2)
    return intersection_len / union_len


# old names kept so notebooks/tests do not break
def shingles(text, k=K):
    return shingle_text(text, k)


def jaccard(a, b):
    return jaccard_similarity(a, b)


def load_chapters():
    rows = []
    shingle_sets = []

    for author_dir in sorted(PROCESSED_DIR.iterdir()):
        if not author_dir.is_dir() or author_dir.name.startswith("_"):
            continue

        for work_dir in sorted(author_dir.iterdir()):
            if not work_dir.is_dir():
                continue

            for chapter_path in sorted(work_dir.glob("*.txt")):
                text = chapter_path.read_text(encoding="utf-8", errors="ignore")
                clean = clean_text(text)
                curr_shingles = shingle_text(clean, K)

                if len(curr_shingles) == 0:
                    continue

                row = {
                    "philosopher": author_dir.name,
                    "work": work_dir.name,
                    "chapter": chapter_path.stem,
                    "path": str(chapter_path.relative_to(ROOT)),
                    "n_shingles": len(curr_shingles),
                }
                rows.append(row)
                shingle_sets.append(curr_shingles)

    return rows, shingle_sets


def main():
    print("loading and cleaning chapters...")
    rows, shingle_sets = load_chapters()
    n = len(rows)
    print(f"got {n} chapters")

    print("computing pairwise jaccard similarity...")
    sim_matrix = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        sim_matrix[i, i] = 1.0
        for j in range(i + 1, n):
            score = jaccard_similarity(shingle_sets[i], shingle_sets[j])
            sim_matrix[i, j] = score
            sim_matrix[j, i] = score

        if (i + 1) % 10 == 0:
            print(f"  row {i + 1}/{n}")

    np.save(JACCARD_PATH, sim_matrix)
    print(f"saved {JACCARD_PATH}")

    fieldnames = ["philosopher", "work", "chapter", "path", "n_shingles"]
    with INDEX_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved {INDEX_PATH}")


if __name__ == "__main__":
    main()
