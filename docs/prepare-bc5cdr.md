# Deterministic local BC5CDR disease-only conversion

This completes the source-to-BIO conversion stage of [issue #39](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/issues/39), not independent-dataset model experiments. Acquisition and rights rationale is in [the BC5CDR source qualification](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/pull/41). Download the original three annotated PubTator split files and `README.txt` from the official NIH/NLM release (`https://ftp.ncbi.nlm.nih.gov/pub/lu/BC5CDR/`), and the pinned official NCBI Disease archives for the overlap check. Keep these files and converted data outside version control.

```sh
python code/prepare_official_bc5cdr.py \
  --source /path/to/original-bc5cdr \
  --ncbi-archives /path/to/official-ncbi-archives \
  --out results/bc5cdr-official
python -m unittest discover -s tests -p test_official_bc5cdr.py -v
```

The converter validates the pinned source file and release README hashes; the exact published counts; document and annotation PMIDs; mention surfaces/offsets and concept ID format; CID relation references; and exact disease span boundaries. The same text-only word/punctuation tokenizer as NCBI is reused, with **no** NCBI-specific partial-span exceptions. Chemical rows and relation rows are validated but excluded from disease-only output; chemical boundaries do not influence tokenization. Retains the original document order and all abstracts, including any without a disease mention. Refuses duplicate PMIDs/normalized texts and cross-split/external-NCBI exact overlaps. It pins the generated BIO and normalized split fingerprint, writing files only after all split checks succeed. It refuses to overwrite an existing output directory.

The [actual aggregate conversion receipt](bc5cdr-conversion-preflight.json) records the source/derived digests, counts, all 12 zero-overlap pair checks, and model status `not_run`. Two independent converter invocations returned byte-identical output. Each BIO file, reloaded in document mode, independently matched the recorded normalized token/label fingerprint and disease-start count.

| Split | Abstracts | Disease mentions (B-DISEASE) | Tokens |
| --- | ---: | ---: | ---: |
| Train | 500 | 4,182 | 118,170 |
| Development | 500 | 4,244 | 117,451 |
| Test | 500 | 4,424 | 124,748 |

**No explanation or recognition metrics were generated.** This is a fixed preflight check, not model tuning. BC5CDR-specific training and final issue #39 experiments must follow the independently frozen protocol once the NCBI study is ready. This overlap check detects only duplicates of identifiers and exact normalized text, not semantic near-duplicates or model pretraining contamination. Do not copy raw input, converted BIO, model weights, or per-token predictions into Git.
