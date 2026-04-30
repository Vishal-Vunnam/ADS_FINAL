# chapter / section splitting for each work
import csv
import re
from pathlib import Path

from clean import strip_boilerplate


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST = ROOT / "data" / "manifest.csv"
LOG_PATH = PROCESSED_DIR / "_segmentation_log.csv"

ROMAN = r"[IVXLC]+"
MIN_CHAPTER_TOKENS = 500
FALLBACK_CHUNK_TOKENS = 2000

CHAPTER_RE = re.compile(rf"^CHAPTER {ROMAN}\b.*$", re.MULTILINE)
LECTURE_RE = re.compile(rf"^(?:LECTURE|Lecture) {ROMAN}\b.*$", re.MULTILINE)
PART_RE = re.compile(rf"^PART {ROMAN}\b.*$", re.MULTILINE)
SECTION_PART_RE = re.compile(rf"^(SECTION|PART) {ROMAN}\b.*$", re.MULTILINE)
NIETZSCHE_ESSAY_RE = re.compile(r"^(FIRST|SECOND|THIRD) ESSAY\b.*$", re.MULTILINE)
DEWEY_CH_RE = re.compile(
    r"^Chapter (One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|"
    r"Eleven|Twelve|Thirteen|Fourteen|Fifteen|Sixteen|Seventeen|"
    r"Eighteen|Nineteen|Twenty|Twenty-\w+)\b.*$",
    re.MULTILINE,
)
HUME_PART_RE = re.compile(rf"^(BOOK {ROMAN}|PART {ROMAN})\b.*$", re.MULTILINE)
KANT_RE = re.compile(
    rf"^(FIRST|SECOND|THIRD) (PART|DIVISION)\b.*$|^BOOK {ROMAN}\b.*$",
    re.MULTILINE,
)
SECTION_RE = re.compile(rf"^SECTION {ROMAN}\b.*$", re.MULTILINE)

WORK_REGEX = {
    "5827": CHAPTER_RE,
    "4363": CHAPTER_RE,
    "52319": NIETZSCHE_ESSAY_RE,
    "26163": CHAPTER_RE,
    "56852": CHAPTER_RE,
    "53430": CHAPTER_RE,
    "15000": CHAPTER_RE,
    "11224": CHAPTER_RE,
    "34901": CHAPTER_RE,
    "2529": LECTURE_RE,
    "57628": CHAPTER_RE,
    "10615": CHAPTER_RE,
    "40089": CHAPTER_RE,
    "9662": SECTION_PART_RE,
    "59": PART_RE,
    "852": DEWEY_CH_RE,
    "5116": LECTURE_RE,
    "4705": HUME_PART_RE,
    "4280": KANT_RE,
    "39064": SECTION_RE,
}


def split_by_markers(text, marker_re):
    matches = list(marker_re.finditer(text))

    if len(matches) < 3:
        return None

    chapters = []
    for i, match in enumerate(matches):
        start = match.start()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        body = text[start:end].strip()
        if len(body.split()) >= MIN_CHAPTER_TOKENS:
            chapters.append(body)

    if len(chapters) < 3:
        return None

    return chapters


def fixed_chunks(text):
    tokens = text.split()
    chunks = []

    for i in range(0, len(tokens), FALLBACK_CHUNK_TOKENS):
        chunk = " ".join(tokens[i:i + FALLBACK_CHUNK_TOKENS])
        chunks.append(chunk)

    return chunks


def slugify(text):
    clean = re.sub(r"[^a-z0-9]+", "_", text.lower())
    return clean.strip("_")


def clear_old_segments(out_dir):
    for old_path in out_dir.glob("chapter_*.txt"):
        old_path.unlink()

    for old_path in out_dir.glob("chunk_*.txt"):
        old_path.unlink()


def write_segments(out_dir, prefix, chapters):
    token_counts = []

    for i, chapter in enumerate(chapters, 1):
        out_path = out_dir / f"{prefix}_{i:02d}.txt"
        out_path.write_text(chapter, encoding="utf-8")
        token_counts.append(len(chapter.split()))

    return token_counts


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    log_rows = []

    for row in rows:
        gutenberg_id = row["gutenberg_id"].strip()
        if not gutenberg_id:
            continue

        raw_path = RAW_DIR / f"{gutenberg_id}.txt"
        if not raw_path.exists():
            print(f"skip {gutenberg_id} -- no raw file")
            continue

        raw_text = raw_path.read_text(encoding="utf-8", errors="ignore")
        try:
            body = strip_boilerplate(raw_text)
        except ValueError as e:
            print(f"  ! {gutenberg_id}: {e}")
            continue

        regex = WORK_REGEX.get(gutenberg_id)
        chapters = None
        if regex is not None:
            chapters = split_by_markers(body, regex)

        method = "regex"
        if chapters is None:
            chapters = fixed_chunks(body)
            method = "fixed"

        author_slug = slugify(row["philosopher"])
        work_slug = slugify(row["work"])
        out_dir = PROCESSED_DIR / author_slug / work_slug
        out_dir.mkdir(parents=True, exist_ok=True)

        prefix = "chapter"
        if method == "fixed":
            prefix = "chunk"

        clear_old_segments(out_dir)
        token_counts = write_segments(out_dir, prefix, chapters)

        mean_tokens = 0
        if len(token_counts) > 0:
            mean_tokens = sum(token_counts) // len(token_counts)

        log_rows.append({
            "gutenberg_id": gutenberg_id,
            "philosopher": row["philosopher"],
            "work": row["work"],
            "method": method,
            "n_segments": len(chapters),
            "mean_tokens": mean_tokens,
        })

    fieldnames = ["gutenberg_id", "philosopher", "work", "method", "n_segments", "mean_tokens"]
    with LOG_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\nlog written to {LOG_PATH}")


if __name__ == "__main__":
    main()
