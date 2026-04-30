import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

# kmeans + gmm clustering over tfidf chapter vectors
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from clean import clean_text


ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_PATH = PROCESSED_DIR / "chapter_index.csv"
CLUSTERS_PATH = PROCESSED_DIR / "chapter_clusters.csv"

ERA = {
    "descartes": "modern",
    "locke": "modern",
    "hume": "modern",
    "kant": "modern",
    "hegel": "modern",
    "mill": "modern",
    "nietzsche": "modern",
    "schopenhauer": "modern",
    "james": "contemp",
    "russell": "contemp",
    "dewey": "contemp",
    "bergson": "contemp",
    "moore": "contemp",
    "santayana": "contemp",
}

SCHOOL = {
    "descartes": "rationalism",
    "locke": "empiricism",
    "hume": "empiricism",
    "kant": "idealism",
    "hegel": "idealism",
    "mill": "utilitarianism",
    "nietzsche": "existential",
    "schopenhauer": "post-kantian",
    "james": "pragmatism",
    "russell": "analytic",
    "dewey": "pragmatism",
    "bergson": "continental",
    "moore": "analytic",
    "santayana": "naturalism",
}


def purity(labels, truth):
    cluster_map = defaultdict(list)

    for label, true_value in zip(labels, truth):
        cluster_map[label].append(true_value)

    correct = 0
    for label in cluster_map.keys():
        counts = Counter(cluster_map[label])
        correct += counts.most_common(1)[0][1]

    return correct / len(labels)


def load_rows():
    with INDEX_PATH.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def load_clean_texts(rows):
    texts = []

    for row in rows:
        path = ROOT / row["path"]
        text = path.read_text(encoding="utf-8", errors="ignore")
        texts.append(clean_text(text))

    return texts


def make_tfidf_matrix(texts):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


def find_best_kmeans(X, min_k=4, max_k=12):
    best_k = None
    best_score = -1
    best_labels = None

    for k in range(min_k, max_k + 1):
        model = KMeans(n_clusters=k, random_state=0, n_init=10)
        model.fit(X)

        score = silhouette_score(
            X,
            model.labels_,
            metric="cosine",
            sample_size=min(300, X.shape[0]),
            random_state=0,
        )
        print(f"  k={k}  silhouette={score:.4f}")

        if score > best_score:
            best_k = k
            best_score = score
            best_labels = model.labels_

    return best_k, best_score, best_labels


def run_gmm(X, n_components):
    svd = TruncatedSVD(n_components=50, random_state=0)
    X_reduced = svd.fit_transform(X)

    model = GaussianMixture(
        n_components=n_components,
        covariance_type="diag",
        random_state=0,
        n_init=3,
    )
    labels = model.fit_predict(X_reduced)
    return labels


def print_cluster_composition(labels, schools):
    comp = defaultdict(Counter)

    for label, school in zip(labels, schools):
        comp[label][school] += 1

    for label in sorted(comp.keys()):
        pieces = []
        for school, count in comp[label].most_common():
            pieces.append(f"{school}={count}")
        print(f"  cluster {label}: " + ", ".join(pieces))


def save_cluster_rows(rows, eras, schools, kmeans_labels, gmm_labels):
    fieldnames = ["philosopher", "work", "chapter", "era", "school", "kmeans", "gmm"]

    with CLUSTERS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row, era, school, km, gm in zip(rows, eras, schools, kmeans_labels, gmm_labels):
            writer.writerow({
                "philosopher": row["philosopher"],
                "work": row["work"],
                "chapter": row["chapter"],
                "era": era,
                "school": school,
                "kmeans": int(km),
                "gmm": int(gm),
            })


def main():
    rows = load_rows()
    print(f"loaded {len(rows)} chapters")

    print("reading and cleaning texts...")
    texts = load_clean_texts(rows)

    print("building tfidf matrix...")
    X, vectorizer = make_tfidf_matrix(texts)
    print(f"  shape={X.shape}")

    eras = []
    schools = []
    for row in rows:
        philosopher = row["philosopher"]
        eras.append(ERA[philosopher])
        schools.append(SCHOOL[philosopher])

    print("\nkmeans silhouette sweep:")
    best_k, best_score, kmeans_labels = find_best_kmeans(X)

    print(f"\nbest k = {best_k} (silhouette={best_score:.4f})")
    print(f"  era purity:    {purity(kmeans_labels, eras):.3f}")
    print(f"  school purity: {purity(kmeans_labels, schools):.3f}")

    print("\ntruncated svd -> gmm...")
    gmm_labels = run_gmm(X, best_k)
    print(f"  era purity:    {purity(gmm_labels, eras):.3f}")
    print(f"  school purity: {purity(gmm_labels, schools):.3f}")

    print("\ncluster x school composition (kmeans):")
    print_cluster_composition(kmeans_labels, schools)

    save_cluster_rows(rows, eras, schools, kmeans_labels, gmm_labels)
    print(f"\nsaved {CLUSTERS_PATH}")


if __name__ == "__main__":
    main()
