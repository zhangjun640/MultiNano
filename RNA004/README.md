# MultiNano RNA004 preprocessing and feature extraction

[RNA002 / RNA004 comparison](../docs/PREPROCESSING.md) · [RNA002 guide](../docs/RNA002.md) · [中文指南](README.zh-CN.md)

This simplified package exposes the original MultiNano RNA004 calculations through a portable workflow:

```text
POD5 -> FAST5 + matching PASS FASTQ
  -> minimap2 -> f5c RNA004 5-mer event alignment
  -> read features -> global sort -> unique-read site aggregation -> c20
```

It accepts single- and multi-read FAST5 without Tombo corrected groups. Paths, references and truth labels are supplied as arguments. It processes all eligible input rows without the historical 2,000-row probe limit.

Run on **Linux or WSL**. Commands below start inside this directory (`cd RNA004` from the repository root).

## 1. Set up the preprocessing environment

```bash
conda env create -f environment.yml
conda activate MultiNano-RNA004
```

The environment specifies dependency ranges, not a fully tested environment lock. Dorado is installed separately if re-basecalling is needed. Use the original MultiNano model environment for training and prediction.

| File | Purpose |
| --- | --- |
| `run_pipeline.sh` | Combined alignment, extraction and aggregation |
| `scripts/extract.py` | Read-level extraction |
| `scripts/rna004_schema.py` | Original signal calculations and CIGAR features |
| `scripts/aggre_features_to_site_level.py` | Site aggregation and c20 selection |
| `models/rna004.nucleotide.5mer.model` | Required external f5c pore model |
| `examples/targets.tsv` | Coordinate/label example |
| `SOURCE.json`, `VALIDATION.md`, `validation.json`, `SHA256SUMS.txt` | Provenance, validation scope and hashes |

## 2. Prepare raw signals

Use existing FAST5 directly. For POD5, convert the container:

```bash
pod5 convert to_fast5 /data/raw_pod5/*.pod5 --output /data/work/fast5
```

The extractor retrieves signal by internal read ID; filenames need not equal read IDs. This conversion does not basecall the reads or add Tombo alignments.

## 3. Prepare matching PASS FASTQ

Reuse the original PASS FASTQ when available, preserving its filtering policy. Read IDs must match the raw signals. Otherwise use an RNA004 Dorado model:

```bash
# Historical example: record the actual model and PASS threshold for your run.
MODEL=/models/rna004_130bps_sup@v5.2.0
PASS_Q=7
dorado basecaller "$MODEL" /data/raw_pod5 --min-qscore "$PASS_Q" \
  > /data/work/pass.bam
samtools fastq /data/work/pass.bam > /data/work/pass.fastq
```

The model and threshold are examples, not a statement that all original datasets used them or that this is the newest model. See [Dorado model selection](https://software-docs.nanoporetech.com/dorado/latest/models/selection/). Record tool/model versions and the dataset-specific PASS policy. Modification tags and move tables are not required by this f5c-based extractor.

## 4. Align reads to a sense reference

Use a **sense-oriented transcript or synthetic-construct reference**. The extractor accepts `+` alignments to it. Direct antisense genomic alignments are unsupported. A targets table can map a transcript site to a genomic coordinate and negative genomic strand.

The manual commands below require a new output directory:

```bash
RAW=/data/work/fast5
READS=/data/work/pass.fastq
REF=/data/reference/transcripts.fa
OUT=/data/results/sample_rna004
THREADS=16
MAPQ=20

mkdir -p "$OUT/tmp"
# For compressed input instead use: gzip -cd "$READS" > "$OUT/reads.fastq"
cp "$READS" "$OUT/reads.fastq"
ln -s "$REF" "$OUT/reference.fa"
samtools faidx "$OUT/reference.fa"

set -o pipefail
minimap2 -t "$THREADS" -ax map-ont --MD "$OUT/reference.fa" "$OUT/reads.fastq" \
  | samtools view -bh -F 2308 - \
  | samtools sort -@ "$THREADS" -o "$OUT/reads.bam" -
samtools quickcheck -v "$OUT/reads.bam"
samtools index "$OUT/reads.bam"
samtools view -h "$OUT/reads.bam" > "$OUT/alignments.sam"
```

`-F 2308` removes unmapped, secondary and supplementary records. Biological datasets default to `MAPQ=20`; set `MAPQ=0` explicitly when reproducing the historical synthetic-construct workflow.

## 5. Align signal events with f5c

```bash
# VBZ-compressed FAST5 needs the HDF5 plugin supplied by ont-fast5-api.
export HDF5_PLUGIN_PATH="$(python -c \
  'import pathlib,ont_fast5_api; print(pathlib.Path(ont_fast5_api.__file__).parent / "vbz_plugin")')"

f5c index -t "$THREADS" -d "$RAW" "$OUT/reads.fastq"
f5c eventalign --rna --pore rna004 \
  --collapse-events --print-read-names --signal-index \
  --min-recalib-events 50 --min-mapq "$MAPQ" \
  --kmer-model models/rna004.nucleotide.5mer.model \
  -t "$THREADS" --iop 4 \
  -b "$OUT/reads.bam" -r "$OUT/reads.fastq" -g "$OUT/reference.fa" \
  -o "$OUT/eventalign.tsv"
```

Use the bundled **5-mer** model explicitly. The serializer assigns event signal to `position + 2`; replacing the pore model with f5c's built-in RNA004 **9-mer** changes that interpretation and requires algorithm changes and validation.

Input must be the **15-column** `--print-read-names --signal-index` TSV; omit `--samples`. Normalization uses the full original raw read, not eventalign sample text. Keep each read's event rows contiguous; reads that reappear in a later block are rejected.

## 6. Extract read-level features

For unlabelled prediction data:

```bash
python scripts/extract.py \
  --eventalign "$OUT/eventalign.tsv" --sam "$OUT/alignments.sam" \
  --reference "$OUT/reference.fa" -i "$RAW" \
  -o "$OUT/features.read.tsv" --min-mapq "$MAPQ" \
  --work-dir "$OUT/tmp"
```

This emits 16 columns at eligible DRACH contexts, without inferring labels from sample names. For measured site labels, add `--targets /data/truth/targets.tsv` or `--targets /data/truth/targets.sqlite3` to the same command. Labelled reads have 17 columns and targeted extraction emits only eligible sites in that truth table.

For uniformly labelled synthetic controls, use `--label 0` or `--label 1` instead. `--targets` and `--label` are mutually exclusive.

The headered targets TSV has these columns (actual separator: TAB):

```text
reference  position0  label  output_reference  output_position0  output_strand
```

The first three are required. `position0` is the center adenine on the input reference, **0-based**; measured labels are `0`/`1`. Optional output fields map to another coordinate system. If omitted, reference ID, position and `+` are retained. Optional `kmer` checks the 11-base context. See [the example](examples/targets.tsv). The original SQLite format uses a `targets` table with `reference`, `position0`, `metadata`.

GLORI/GTF truth construction is outside this package. Check transcript/reference versions, coordinate origins and strand before preparing labels.

## 7. Sort and aggregate sites

```bash
LC_ALL=C sort -t $'\t' -k1,1 -k2,2n -k3,3 -k5,5 \
  --parallel="$THREADS" -S 4G -T "$OUT/tmp" \
  "$OUT/features.read.tsv" > "$OUT/features.read.sorted.tsv"

python scripts/aggre_features_to_site_level.py \
  --input "$OUT/features.read.sorted.tsv" \
  --output "$OUT/features.site.tsv" \
  --output-c20 "$OUT/features.site.c20.tsv" \
  --max-reads 100
```

Group by `(reference, position0, strand)` and deduplicate read IDs per site. Duplicate rows retain the first sorted occurrence. Seed `20261104` selects at most 100 unique reads by deterministic BLAKE2b priority; `--max-reads 0` keeps all unique reads.

The site file retains all valid sites; c20 requires at least 20 retained unique reads. Low coverage is not padded. Unlabelled sites receive final **`-1`** for the existing parser: this is unknown truth, not a negative label. Never use it in supervised training or accuracy calculations. Measured 0/1 labels are retained and site label conflicts are rejected.

## Combined pipeline

Given FAST5, matching PASS FASTQ and a sense reference, run steps 4–7 together:

```bash
THREADS=16 MIN_MAPQ=20 SORT_MEMORY=4G \
  bash run_pipeline.sh /data/fast5 /data/pass.fastq \
  /data/reference/transcripts.fa /data/results/sample_rna004

# Measured site labels:
bash run_pipeline.sh /data/fast5 /data/pass.fastq \
  /data/reference/transcripts.fa /data/results/sample_labelled \
  --targets /data/truth/targets.sqlite3

# Known unmodified synthetic control:
MIN_MAPQ=0 bash run_pipeline.sh /data/fast5 /data/pass.fastq \
  /data/reference/constructs.fa /data/results/unmodified --label 0
```

The output directory must be new/empty. `THREADS`, `MIN_MAPQ`, `SORT_MEMORY` and `SEED` are environment settings. Only `--targets`/`--label` are accepted as extra wrapper arguments; use separate Python CLIs for other options.

Intermediates, f5c/FASTA indices, temporary sort files, `pipeline.log` and `tool_versions.txt` go in the output directory. This full-input pipeline has no automatic resume. For large datasets, extract disjoint read batches, then **sort and aggregate all read rows together**. Concatenating independently aggregated sites does not produce global coverage/deduplication. SAM/signal lookup uses on-disk temporary SQLite indices; reference sequences and the current read's signal/events remain in memory.

## Feature definitions and output schema

- Store 11 reference-oriented bases with DRACH at `[3:8]`; require unique consecutive reference-matching events at all 11 positions.
- Normalize full raw reads with `m=median(raw)`, `s=median(abs(raw-m))/0.6744897501960817`, then `round((raw-m)/s, 6)`; reject zero/nonfinite MAD.
- Slice `[start_idx:end_idx]`, reverse into reference orientation, and calculate mean, median, standard deviation and original length before padding/subsampling.
- Store 65 samples per base: zero-pad short events at both ends; sample long events deterministically without replacement, preserving time order.
- Derive qualities, mismatch, insertion and deletion flags from SAM sequence/CIGAR with the original mapping logic. These are per-base indicators.

Read TSV, without a header:

| Columns | Contents |
| --- | --- |
| 1–6 | reference, position0, strand, transcript_position0, read_id, legacy flag `t` |
| 7 | 11-base sequence |
| 8–11 | Means, medians, standard deviations, original lengths (11 values each) |
| 12 | 11 groups of 65 signal values; commas within groups, semicolons between groups |
| 13–16 | Qualities, mismatches, insertions, deletions (11 values each) |
| 17 | Measured label, only when supplied |

Site TSV, without a header:

```text
reference<TAB>position0<TAB>strand<TAB>C<TAB>11mer<TAB>blob1...blobC<TAB>label
blob = mean||median||std||lengths||signals||quality||mismatch||insertion||deletion
```

There are `C+6` columns. Existing loaders select the center 5 bases: read shape `(73,5)` and default site shape `(20,73,5)`. A 73-channel parsed tensor does not imply that every channel is used by a model.

See the [shared prediction interface](../docs/PREPROCESSING.md#shared-downstream-model-interface). Validate checkpoint performance on the relevant chemistry separately from file-format compatibility.

## Validation and references

[VALIDATION.md](VALIDATION.md) records synthetic checks and unexecuted production steps; [SOURCE.json](SOURCE.json) records provenance, and [SHA256SUMS.txt](SHA256SUMS.txt) lists file hashes. Dorado, real f5c alignment, production extraction and model training were not rerun for this publication.

- [f5c commands](https://hasindu2008.github.io/f5c/docs/commands) and [output specification](https://hasindu2008.github.io/f5c/docs/output)
- [m6Anet RNA004 preprocessing and model separation](https://m6anet.readthedocs.io/en/latest/release_notes.html)
- [POD5 conversion tools](https://pod5-file-format.readthedocs.io/en/latest/docs/tools.html)
- [Dorado model selection](https://software-docs.nanoporetech.com/dorado/latest/models/selection/)
