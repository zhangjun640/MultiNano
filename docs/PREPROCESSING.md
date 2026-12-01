# RNA002 and RNA004 preprocessing

Run commands from the repository root unless a section explicitly changes directory. Both workflows produce MultiNano TSV features, but use chemistry-specific signal alignment and separate preprocessing environments.

| Stage | RNA002: original workflow | RNA004: simplified workflow |
| --- | --- | --- |
| Signal input | Single-read FAST5 | Single- or multi-read FAST5; convert POD5 to FAST5 first |
| Basecalling | Guppy RNA002 model, with basecalls written into FAST5 | Existing matching PASS FASTQ, or Dorado with an RNA004 model |
| Sequence alignment | minimap2 + samtools | minimap2 + samtools |
| Signal alignment | Tombo RNA re-squiggle, stored in corrected FAST5 groups | f5c `eventalign --rna --pore rna004`, using the bundled **5-mer** model |
| Basecall/error features | Per-read sam2tsv files | SAM sequence, qualities and CIGAR; no sam2tsv step |
| Read extraction | `MultiNano-main/MultiNano/scripts/extract.py` | `RNA004/scripts/extract.py` |
| Stored context | Use `-k 11 -s 65` for the existing model loaders | Fixed 11-base context, 65 signal samples per base |
| Model input | Center 5 bases of the stored context | Same TSV structure and center-5-base parsing |
| Site aggregation | Original aggregation script; explicitly set unknown label | RNA004 aggregation: strand-aware grouping, unique read IDs, deterministic cap of 100 |
| Site prediction input | Coverage at least 20 | `features.site.c20.tsv`, at least 20 retained unique reads |
| Detailed commands | [RNA002 guide](RNA002.md) | [RNA004 guide](../RNA004/README.md) |

```text
RNA002: FAST5 -> Guppy -> Tombo corrected FAST5 + sam2tsv
                -> RNA002 extractor -> sort -> site aggregation -> c20

RNA004: POD5 -> FAST5 ----------------------------+
        POD5 -> Dorado -> matching PASS FASTQ ----+-> minimap2 / samtools
                                                   -> f5c RNA004 5-mer eventalign
                                                   -> RNA004 extractor
                                                   -> sort / deduplicate / cap / c20
```

## RNA002 quick start

Follow the [RNA002 guide](RNA002.md) to prepare Tombo-corrected single-read FAST5 and per-read error files. From the repository root:

```bash
export PYTHONPATH="$PWD/MultiNano-main${PYTHONPATH:+:$PYTHONPATH}"
python MultiNano-main/MultiNano/scripts/extract.py \
  -i /data/rna002/corrected_fast5 -o /data/rna002/features \
  --errors_dir /data/rna002/errors \
  --corrected_group RawGenomeCorrected_001 --w_is_dir yes \
  -k 11 -s 65 -n 16
```

Here `-k 11` is the **stored context length**. The model's `--seq_lens 5` selects its center 5 bases; these are different parameters.

## RNA004 quick start

```bash
conda env create -f RNA004/environment.yml
conda activate MultiNano-RNA004

# Only when input signals are POD5:
pod5 convert to_fast5 /data/rna004/pod5/*.pod5 \
  --output /data/rna004/fast5

# Use existing matching PASS FASTQ and a sense transcript/construct reference.
THREADS=16 MIN_MAPQ=20 SORT_MEMORY=4G \
  bash RNA004/run_pipeline.sh \
  /data/rna004/fast5 /data/rna004/pass.fastq \
  /data/reference/transcripts.fa /data/results/sample_rna004
```

The output directory must be new or empty. The pipeline writes `features.read.tsv`, `features.site.tsv`, `features.site.c20.tsv`, summaries, logs and intermediate alignment files. For known synthetic constructs, the historical workflow uses `MIN_MAPQ=0`; this is an explicit dataset choice.

Use `--targets /data/truth/targets.tsv` or `--targets /data/truth/targets.sqlite3` for measured site labels. Use `--label 0` or `--label 1` only for controls with a known uniform label. See the [full RNA004 guide](../RNA004/README.md) for the schema and separate commands.

## Shared downstream model interface

The model environment is separate from the RNA004 preprocessing environment. Supply your own appropriate trained checkpoints.

```bash
conda activate MultiNano
# From the repository root:
export PYTHONPATH="$PWD/MultiNano-main${PYTHONPATH:+:$PYTHONPATH}"

python MultiNano-main/MultiNano/scripts/predict_rl.py \
  --model /data/models/read_model.pt \
  --input_file /data/results/sample_rna004/features.read.tsv \
  --output_file /data/results/sample_rna004/read_predictions.tsv

python MultiNano-main/MultiNano/scripts/predict_sl.py \
  --model /data/models/site_model.pt \
  --input_file /data/results/sample_rna004/features.site.c20.tsv \
  --output_file /data/results/sample_rna004/site_predictions.tsv
```

RNA002 features use the same prediction entry points. A compatible file format does **not** establish that a checkpoint trained on RNA002 is calibrated for RNA004. Train or validate checkpoints for the chemistry, reference and intended task. No new trained RNA004 weights are included with this preprocessing package.

Unlabelled RNA004 reads have 16 columns. Their aggregated sites carry `-1` as an integer **unknown-label placeholder**, which the prediction parser accepts. Never use that value as a supervised training label or as experimental truth in an evaluation. Site coverage counts available reads; repeated sampling in a model loader cannot create independent evidence.

## Relationship to other workflows

The documentation follows the separation used in the [m6Anet RNA004 release notes](https://m6anet.readthedocs.io/en/latest/release_notes.html): chemistry-specific event alignment, feature preparation, then a chemistry-appropriate prediction model. That m6Anet RNA004 workflow uses an external f5c 5-mer model. Its model checkpoint and feature files are specific to m6Anet and cannot be substituted for MultiNano files.

Current [f5c documentation](https://hasindu2008.github.io/f5c/docs/overview) supports RNA004, with a built-in 9-mer model as well as external models. MultiNano's included serializer interprets event position as a **5-mer start** and uses `position + 2` as its center. Keep the bundled 5-mer model for this implementation. Changing to 9-mer requires adapting and validating the extraction algorithm.

[Dorado](https://software-docs.nanoporetech.com/dorado/latest/models/selection/) supplies the RNA004 basecalls here. Its modified-base calling models are a separate inference route; Dorado modification tags are not required inputs or truth labels for this MultiNano extractor. Record the actual basecaller version, model name and PASS threshold for each dataset.

The [Tombo repository](https://github.com/nanoporetech/tombo) is unsupported upstream. The RNA002 guide preserves the original MultiNano workflow for reproducibility; keep its legacy tools isolated from the RNA004 environment.

## Validation status

The RNA004 package has synthetic regression checks for signal serialization, single/multi-read FAST5, CIGAR mapping, labels, deduplication, site coverage and compatibility with existing MultiNano loaders. See [validation details](../RNA004/VALIDATION.md). Dorado, real f5c alignment, a full production extraction and model training were **not rerun** as part of this code publication.

## 中文说明

RNA002 和 RNA004 的预处理在本仓库中并列提供：RNA002 沿用 Guppy/Tombo，RNA004 使用 Dorado（或已有 PASS FASTQ）和 f5c。两者提取入口不同，输出使用 MultiNano TSV 格式。请按上表选择对应指南。RNA004 的 5-mer 孔模型、11-mer 保存上下文和模型读取的中心 5-mer 分别承担不同作用；不能直接互换。格式兼容不代表 RNA002 权重已经在 RNA004 上完成验证。
