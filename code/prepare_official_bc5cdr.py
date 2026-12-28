"""Prepare official BC5CDR disease-only BIO data and a no-content audit.

Reads only pinned local publisher files and official NCBI archives. It
performs source/overlap/conversion preflight, not model training, selection,
or explanation evaluation. Outputs remain local; no network calls.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata
import zipfile

from data_loader import NERDataset
from prepare_official_ncbi import (
    COUNTS as NCBI_COUNTS, SOURCES as NCBI_SOURCES,
    bio_tokens, digest, parse_pubtator as parse_ncbi_pubtator,
)
from run_artifacts import fingerprint

SOURCES = {
    "train": ("CDR_TrainingSet.PubTator.txt", "7afcec134e3d4871e74b0398d92850d3c9ac94c0bdc780003f2d60184c012bd8"),
    "dev": ("CDR_DevelopmentSet.PubTator.txt", "9e18d8e700168887a7919e62f67ac2ce2357e3f409a48ee992906abdd80fe3e5"),
    "test": ("CDR_TestSet.PubTator.txt", "a3c48d5f35bdfce20c2371778abedc9fd24d1da092207072e5181ad53c8d0e2f"),
}
COUNTS = {"train": (500, 4182, 5203, 1038), "dev": (500, 4244, 5347, 1012),
          "test": (500, 4424, 5385, 1066)}
README_SHA = "926992c39d681becfdf9ba907de8d9e5096d1b44eabc014d22ba8f8d387a491f"
# Pin derived BIO, normalized split fingerprint and token count independently of
# the source bytes; updated only by an explicit new conversion-protocol review.
DERIVED = {
    'train': (118170,
        '3810387809bf0ee0b8ff65841cc0ddd8731e199843a0ec1d51c7add6c87020cd',
        'ddb07f327aaac2c0a36b7efc8835047f11e5d051d594ecaa78f70d42fb393358'),
    'dev': (117451,
        'ee4fa13551cd2277ad79fb8763fdad61ed6fa1bef64d3d8d0dc6b727e104a5d4',
        '7f5e52fb44e38f882ced90fc95b7168c1c86bd18618165ddc8b7af285d3be07a'),
    'test': (124748,
        'b8a216ea36dfb0047facda86620a59180f9c1fde973e84f02e9df8283d9adef2',
        '4038def7a58ba9d8265468bf62b3405bc35ac1f5d635116ab50ce5b0aa0f8e66'),
}


@dataclass(frozen=True)
class Record:
    pmid: str
    content: str
    diseases: tuple[tuple[int, int], ...]
    chemicals: int
    relations: int


def normalized_content_hash(content):
    normalized = " ".join(unicodedata.normalize("NFKC", content).casefold().split())
    return digest(normalized.encode("utf-8"))


def parse_pubtator(raw):
    """Strictly validate disease/chemical mentions and CID concept references.

    A seventh mention column is optional source metadata; it may be empty in
    the pinned release. Chemical spans and CID rows are structurally validated
    but never projected into BIO tags. Disease spans must be nonoverlapping.
    Exact token-boundary matching occurs during disease conversion.
    """
    records = []
    for block in re.split(r"\n\s*\n", raw.strip("\r\n")):
        lines = block.splitlines()
        if len(lines) < 2 or "|t|" not in lines[0] or "|a|" not in lines[1]:
            raise ValueError("Invalid BC5CDR PubTator header")
        pmid, title = lines[0].split("|t|", 1)
        aid, abstract = lines[1].split("|a|", 1)
        if pmid != aid or not pmid.isdigit() or not title or not abstract:
            raise ValueError("Inconsistent BC5CDR document identifier or header")
        text = title + " " + abstract
        diseases, relations, seen = [], [], set()
        chemicals = 0
        concepts = {"Disease": set(), "Chemical": set()}
        for row in lines[2:]:
            fields = row.split("\t")
            if fields[0] != pmid or row in seen:
                raise ValueError(f"Inconsistent or duplicate annotation for PMID {pmid}")
            seen.add(row)
            if len(fields) == 4:
                _, relation, chemical, disease = fields
                if relation != "CID" or not chemical or not disease:
                    raise ValueError(f"Invalid CID metadata for PMID {pmid}")
                relations.append((chemical, disease))
                continue
            if len(fields) not in {6, 7} or not all(fields[:6]):
                raise ValueError(f"Malformed mention annotation for PMID {pmid}")
            _, begin, end, surface, kind, concept = fields[:6]
            if not begin.isdigit() or not end.isdigit() or kind not in concepts:
                raise ValueError(f"Invalid mention metadata for PMID {pmid}")
            a, b = int(begin), int(end)
            if not 0 <= a < b <= len(text) or text[a:b] != surface:
                raise ValueError(f"Invalid mention surface/offset for PMID {pmid}: {a}:{b}")
            identifiers = concept.split("|")
            if not all(identifiers) or any(x.strip() != x for x in identifiers):
                raise ValueError(f"Invalid mention concept ID for PMID {pmid}")
            concepts[kind].update(identifiers)
            if kind == "Disease":
                diseases.append((a, b))
            else:
                chemicals += 1
        if any(c not in concepts["Chemical"] or d not in concepts["Disease"]
               for c, d in relations):
            raise ValueError(f"CID references absent mention concept for PMID {pmid}")
        diseases.sort()
        if any(x[1] > y[0] for x, y in zip(diseases, diseases[1:])):
            raise ValueError(f"Overlapping disease annotations for PMID {pmid}")
        records.append(Record(pmid, text, tuple(diseases), chemicals, len(relations)))
    return records


def identity_sets(records, *, allow_identical_duplicate=False):
    """Return unique PMIDs and normalized exact-text hashes; reject duplicates."""
    by_pmid = {}
    for pmid, content in records:
        if pmid in by_pmid and (not allow_identical_duplicate or by_pmid[pmid] != content):
            raise ValueError("Duplicate PMID or inconsistent duplicate content")
        by_pmid[pmid] = content
    hashes = {normalized_content_hash(content) for content in by_pmid.values()}
    if len(hashes) != len(by_pmid):
        raise ValueError("Duplicate normalized text content within corpus split")
    return set(by_pmid), hashes


def require_disjoint(left, right):
    pmids = len(left[0] & right[0])
    texts = len(left[1] & right[1])
    if pmids or texts:
        raise ValueError(f"Cross-split PMID/normalized text overlap: {pmids}/{texts}")
    return {"pmid_overlap": pmids, "normalized_exact_text_overlap": texts}


def get_ncbi_identities(archives):
    identities = {}
    for split, (filename, sha) in NCBI_SOURCES.items():
        archive = archives / filename
        if digest(archive.read_bytes()) != sha:
            raise ValueError(f"Unexpected NCBI archive hash for {split}")
        with zipfile.ZipFile(archive) as z:
            name = filename.replace(".zip", ".txt")
            if z.namelist() != [name]:
                raise ValueError("Unexpected official NCBI archive contents")
            docs = parse_ncbi_pubtator(z.read(name).decode("utf-8-sig"))
        # The pinned train release contains precisely one previously audited
        # identical duplicate. No other split permits duplicate records.
        found = identity_sets([(x[0], x[1]) for x in docs],
                              allow_identical_duplicate=split == "train")
        if (len(docs), len(found[0])) != NCBI_COUNTS[split][:2]:
            raise ValueError("Unexpected official NCBI document counts")
        for other in identities.values():
            require_disjoint(other, found)
        identities[split] = found
    return identities


def convert_records(records, split):
    """Convert while preserving document order and text-only token boundaries."""
    sequences = []
    for r in records:
        # Do not allow the NCBI-specific train projection exceptions here.
        pairs, partial = bio_tokens(r.content, r.diseases, pmid=r.pmid, split="bc5cdr")
        if not pairs or partial:
            raise ValueError("Unexpected empty document or disease-token projection")
        if sum(tag == "B-DISEASE" for _, tag in pairs) != len(r.diseases):
            raise ValueError("Disease annotation coverage mismatch")
        sequences.append(pairs)
    payload = "\n\n".join("\n".join(f"{word}\t{tag}" for word, tag in seq)
                          for seq in sequences) + "\n"
    ds = NERDataset([[word for word, _ in seq] for seq in sequences],
                    [[tag for _, tag in seq] for seq in sequences], f"bc5cdr-{split}")
    return payload, fingerprint(ds)


def prepare(source_dir, ncbi_archives, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    if digest((source_dir / "README.txt").read_bytes()) != README_SHA:
        raise ValueError("Unexpected BC5CDR release README hash")
    ncbi = get_ncbi_identities(ncbi_archives)
    splits, payloads, identities, overlap = {}, {}, {}, {}
    for split, (filename, expected_sha) in SOURCES.items():
        raw = (source_dir / filename).read_bytes()
        if digest(raw) != expected_sha:
            raise ValueError(f"Unexpected BC5CDR source hash for {split}")
        docs = parse_pubtator(raw.decode("utf-8-sig"))
        counts = (len(docs), sum(len(x.diseases) for x in docs),
                  sum(x.chemicals for x in docs), sum(x.relations for x in docs))
        if counts != COUNTS[split]:
            raise ValueError(f"Unexpected BC5CDR source counts for {split}")
        found = identity_sets([(x.pmid, x.content) for x in docs])
        for previous, other in identities.items():
            overlap[f"bc5cdr:{split}/bc5cdr:{previous}"] = require_disjoint(found, other)
        for nsplit, other in ncbi.items():
            overlap[f"bc5cdr:{split}/ncbi:{nsplit}"] = require_disjoint(found, other)
        identities[split] = found
        payload, info = convert_records(docs, split)
        bio_sha = digest(payload.encode("utf-8"))
        if (info["tokens"], bio_sha, info["sha256"]) != DERIVED[split]:
            raise ValueError(f"Unexpected BC5CDR derived split fingerprint for {split}")
        splits[split] = {"source": filename, "source_sha256": expected_sha,
                         "documents": counts[0], "disease_mentions": counts[1],
                         "skipped_chemical_mentions": counts[2], "skipped_cid_relations": counts[3],
                         "empty_disease_documents": sum(not x.diseases for x in docs),
                         "tokens": info["tokens"], "bio_sha256": bio_sha,
                         "normalized_split_sha256": info["sha256"],
                         "pmid_sha256": digest("\n".join(x.pmid for x in docs).encode()),
                         "normalized_text_set_sha256": digest("\n".join(sorted(found[1])).encode())}
        payloads[split] = payload
    manifest = {
        "source": "https://ftp.ncbi.nlm.nih.gov/pub/lu/BC5CDR/",
        "release_readme_sha256": README_SHA,
        "protocol": "disease-only BIO; text-only Unicode word/punctuation tokenizer; one abstract per block; exact disease offsets and token boundaries; chemical and CID records validated then excluded",
        "overlap_protocol": "PMID and NFKC/casefold/whitespace-collapse exact text hashes; not semantic deduplication or pretraining audit",
        "ncbi_archive_sha256": {split: sha for split, (_, sha) in NCBI_SOURCES.items()},
        "ncbi_unique_documents": {split: len(pair[0]) for split, pair in ncbi.items()},
        "splits": splits, "overlap": overlap,
        "status": "source_and_conversion_preflight_only",
        "training_status": "not_run", "explanation_status": "not_run",
    }
    # All source/derived checks finish before emitting data.
    output_dir.mkdir(parents=True, exist_ok=False)
    for split, payload in payloads.items():
        (output_dir / f"{split}.iob").write_bytes(payload.encode("utf-8"))
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path, help="original local BC5CDR release files and README")
    p.add_argument("--ncbi-archives", required=True, type=Path, help="pinned NCBI archives for overlap verification")
    p.add_argument("--out", required=True, type=Path, help="new local output directory; do not commit generated files")
    args = p.parse_args(argv)
    print(json.dumps(prepare(args.source, args.ncbi_archives, args.out), indent=2))


if __name__ == "__main__":
    main()
