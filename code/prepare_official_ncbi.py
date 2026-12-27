"""Convert pinned official NCBI Disease PubTator archives to BIO without network access.

Input archives must be independently acquired from NCBI's official download page.
No benchmark score is calculated and no corpus content is sent anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

SOURCES = {
    "train": ("NCBItrainset_corpus.zip", "26157233d70aeda0b2ac1dda4fc9369b0717bd888f5afe511d0c1c6a5ad307a0"),
    "dev": ("NCBIdevelopset_corpus.zip", "61681ad09356619c8f4f3e1738663dd007ad0135720fdc90195120fea944cbe9"),
    "test": ("NCBItestset_corpus.zip", "b978442f39c739deb6619c70e7b07327d9eb1b71aff64996c02a592435583f46"),
}
COUNTS = {"train": (593, 592, 5145), "dev": (100, 100, 787), "test": (100, 100, 960)}
TYPES = {"SpecificDisease", "Modifier", "DiseaseClass", "CompositeMention"}
KNOWN_SURFACE_MISMATCH = ("10923035", 711, 761)
KNOWN_TRAIN_PARTIAL_TOKEN = {("10802668", 105, 131), ("2792129", 195, 240)}
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_pubtator(raw: str):
    """Return validated document blocks; disallow new or unexplained offset mismatches."""
    docs = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        rows = block.splitlines()
        if len(rows) < 2 or "|t|" not in rows[0] or "|a|" not in rows[1]:
            raise ValueError("Invalid PubTator document header")
        pmid, title = rows[0].split("|t|", 1)
        aid, abstract = rows[1].split("|a|", 1)
        if pmid != aid or not pmid.isdigit():
            raise ValueError("Inconsistent document identifier")
        content = title + " " + abstract
        spans, exceptions = [], []
        for row in rows[2:]:
            p, begin, end, surface, kind, _concept = row.split("\t")
            a, b = int(begin), int(end)
            if p != pmid or not 0 <= a < b <= len(content) or kind not in TYPES:
                raise ValueError(f"Invalid span metadata for PMID {pmid}")
            actual = content[a:b]
            if actual != surface:
                # The pinned train release contains precisely this discrepancy.
                if (pmid, a, b) != KNOWN_SURFACE_MISMATCH or actual.replace('"', ' ') != surface:
                    raise ValueError(f"Unrecognized surface/offset mismatch for PMID {pmid}: {a}:{b}")
                exceptions.append([pmid, a, b])
            spans.append((a, b))
        spans.sort()
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            raise ValueError(f"Overlapping annotation for PMID {pmid}")
        docs.append((pmid, content, spans, exceptions))
    return docs


def bio_tokens(content, spans, *, pmid="", split=""):
    """Use text-only tokenization; labels never influence token boundaries.

    Two documented train spans end inside a word. Project those onto the
    overlapping whole token, without modifying tokenization. Evaluation splits
    require exact token boundaries; any other mismatch is an error.
    """
    tokens = [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(content)]
    starts = {a for _, a, _ in tokens}
    ends = {b for _, _, b in tokens}
    partial = []
    projected = []
    for a, b in spans:
        if a not in starts or b not in ends:
            if split != "train" or (pmid, a, b) not in KNOWN_TRAIN_PARTIAL_TOKEN:
                raise ValueError(f"Non-token-aligned annotation for PMID {pmid}: {a}:{b}")
            overlapping = [(x, y) for _, x, y in tokens if x < b and y > a]
            if not overlapping:
                raise ValueError("No token overlaps train annotation")
            partial.append([pmid, a, b])
            a, b = overlapping[0][0], overlapping[-1][1]
        projected.append((a, b))
    if any(left[1] > right[0] for left, right in zip(projected, projected[1:])):
        raise ValueError("Overlap after annotation projection")
    tagged = []
    seen = set()
    cursor = 0
    for token, a, b in tokens:
        while cursor < len(projected) and projected[cursor][1] <= a:
            cursor += 1
        if cursor < len(projected) and projected[cursor][0] <= a and b <= projected[cursor][1]:
            tag = "B-DISEASE" if cursor not in seen else "I-DISEASE"
            seen.add(cursor)
        else:
            tag = "O"
        tagged.append((token, tag))
    if len(seen) != len(projected):
        raise ValueError("At least one annotation has no tokens")
    return tagged, partial


def prepare(input_dir: Path, output_dir: Path) -> dict:
    """Verify official archives, deduplicate identical train record, emit local files/manifest."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    results, documents = {}, {}
    for split, (filename, expected_sha) in SOURCES.items():
        archive = input_dir / filename
        raw = archive.read_bytes()
        if digest(raw) != expected_sha:
            raise ValueError(f"Unexpected source hash for {split}")
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            if names != [filename.replace(".zip", ".txt")]:
                raise ValueError(f"Unexpected zip contents for {split}")
            docs = parse_pubtator(z.read(names[0]).decode("utf-8-sig"))
        seen, duplicate, exceptions = {}, [], []
        for pmid, content, spans, discrepancies in docs:
            record = (content, spans)
            if pmid in seen:
                if split != "train" or pmid != "8528200" or seen[pmid] != record:
                    raise ValueError(f"Unexpected duplicate PMID {pmid} in {split}")
                duplicate.append(pmid)
                continue
            seen[pmid] = record
            exceptions.extend(discrepancies)
        mentions = sum(len(doc[2]) for doc in docs)
        if (len(docs), len(seen), mentions) != COUNTS[split]:
            raise ValueError(f"Unexpected source counts for {split}")
        if duplicate != (["8528200"] if split == "train" else []):
            raise ValueError(f"Unexpected duplicate inventory: {split}")
        if exceptions != ([list(KNOWN_SURFACE_MISMATCH)] if split == "train" else []):
            raise ValueError(f"Unexpected surface discrepancy inventory: {split}")
        for earlier in documents.values():
            if set(seen).intersection(earlier):
                raise ValueError("PMID overlap between source splits")
        documents[split] = seen
        converted = [bio_tokens(*record, pmid=pmid, split=split) for pmid, record in seen.items()]
        sequences = [row[0] for row in converted]
        partial = [item for row in converted for item in row[1]]
        if set(map(tuple, partial)) != (KNOWN_TRAIN_PARTIAL_TOKEN if split == "train" else set()):
            raise ValueError(f"Unexpected partial-token inventory: {split}")
        payload = "\n\n".join("\n".join(f"{word}\t{tag}" for word, tag in seq) for seq in sequences) + "\n"
        results[split] = {"source": filename, "source_sha256": expected_sha,
                          "source_documents": len(docs), "unique_documents": len(seen),
                          "duplicate_pmids_removed": duplicate, "surface_mismatch_offsets": exceptions,
                          "train_partial_token_projection": partial,
                          "mentions": sum(len(v[1]) for v in seen.values()),
                          "tokens": sum(map(len, sequences)), "bio_sha256": digest(payload.encode()),
                          "pmid_sha256": digest("\n".join(seen).encode()), "payload": payload}
    output_dir.mkdir(parents=True, exist_ok=False)
    for split, row in results.items():
        (output_dir / f"{split}.iob").write_text(row.pop("payload"), encoding="utf-8")
    manifest = {"source": "https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/disclaimer.html",
                "protocol": "NCBI disease official archive hashes; duplicate train PMID dropped; fixed text-only unicode regex BIO with two explicit train-only span projections; abstract blocks; all disease mention categories collapsed to DISEASE",
                "splits": results, "benchmark_status": "not_run"}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(prepare(args.archives, args.out), indent=2))


if __name__ == "__main__":
    main()
