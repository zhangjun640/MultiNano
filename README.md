![image]( ./MutliNano.pic.jpg)
# MultiNano: A Deep Learning Framework for m6A Prediction
---
![GitHub release (latest SemVer)](https://img.shields.io/badge/Version-v1.0-yellowgreen)

![GitHub release (latest SemVer)](https://img.shields.io/badge/python-3.8.10-yellowgreen) ![GitHub release (latest SemVer)](https://img.shields.io/badge/torch-2.4.1-blue) ![GitHub release (latest SemVer)](https://img.shields.io/badge/xgboost-2.1.4-yellow) ![GitHub release (latest SemVer)](https://img.shields.io/badge/numpy-1.21.4-green) ![GitHub release (latest SemVer)](https://img.shields.io/badge/pandas-1.4.2-blue) ![GitHub release (latest SemVer)](https://img.shields.io/badge/scikit_learn-1.3.2-red) ![GitHub release (latest SemVer)](https://img.shields.io/badge/matplotlib-3.5.0-blue)
---
**MultiNano** is a deep learning framework designed for predicting m6A RNA modifications using raw electrical signals from Oxford Nanopore sequencing. It provides high accuracy across species and conditions, offering a user-friendly pipeline for researchers. MultiNano supports both training from scratch and direct prediction modes, detailed as follows.
---
You can read our paper directly at [here](https://www.biorxiv.org/content/10.1101/2025.08.04.668591v1.abstract) for more details.
---
## 1. Environment Setup

First, create the Conda environment using the provided `MultiNano.yml` file. This will install all necessary dependencies.

```bash
conda env create -f MultiNano.yml
```

| Option              | Purpose                                                                                                 |
| :------------------ | :------------------------------------------------------------------------------------------------------- |
| `conda env create`  | Creates a new Conda environment.                                                                         |
| `-f <FILE>`         | Specifies the path to the `.yml` file that lists all required packages for the environment.              |

**Tip:** After creation, activate the new environment with `conda activate MultiNano` (the environment name is defined within the `.yml` file).

-----

## Data Pre-processing Pipeline (RNA002)

The original RNA002 workflow is described in steps 2–8 below. For RNA004, use the parallel [RNA004 preprocessing workflow](#data-pre-processing-pipeline-rna004) added after step 8.

| Processing stage | RNA002 | RNA004 |
| :--- | :--- | :--- |
| Raw signals | Single-read FAST5 | Single/multi-read FAST5; convert POD5 first |
| Basecalling | Guppy RNA002 | Dorado RNA004 or existing matching PASS FASTQ |
| Signal alignment | Tombo RNA re-squiggle | f5c with the bundled RNA004 **5-mer** model |
| Error features | Per-read sam2tsv files | SAM sequence, qualities and CIGAR |
| Read features | Original extractor, 11-base context and 65 samples per base | RNA004 extractor, same stored context and signal dimensions |
| Detailed guide | [RNA002](docs/RNA002.md) | [RNA004 English](RNA004/README.md) / [中文](RNA004/README.zh-CN.md) |

The [parallel processing guide](docs/PREPROCESSING.md) provides additional format, coordinate and model-compatibility details. Commands in this README are run from the repository root. Set the package import path before using the original Python scripts:

```bash
export PYTHONPATH="$PWD/MultiNano-main${PYTHONPATH:+:$PYTHONPATH}"
```

This section details the steps required to convert raw Nanopore data into a feature format suitable for model training or prediction.

### 2. Convert *multi-fast5* to *single-fast5*

The first step is to convert the default `multi-fast5` files from the sequencer into `single-fast5` format, as required by Tombo.

```bash
multi_to_single_fast5   -i demo/input_fast5   -s demo/output_fast5_single   --recursive   -t 30
```

| Option        | Purpose                                        |
| :------------ | :--------------------------------------------- |
| `-i <DIR>`    | Input directory containing multi-fast5 files.  |
| `-s <DIR>`    | Output directory to save single-fast5 files.   |
| `--recursive` | Recursively searches for files in subdirectories. |
| `-t <INT>`    | Number of parallel threads to use for conversion. |

### 3. Base-calling with Guppy

Next, perform base-calling on the single-fast5 files. This step generates base calls and writes them back into the fast5 files, which is essential for the subsequent re-squiggling step.

```bash
guppy_basecaller   -i /input/single_fast5   -s /output/basecall   --num_callers 30   --recursive   --fast5_out   --config rna_r9.4.1_70bps_hac.cfg
```

| Option                 | Purpose                                                                     |
| :--------------------- | :-------------------------------------------------------------------------- |
| `-i <DIR>`             | Input directory of single-fast5 files.                                      |
| `-s <DIR>`             | Output directory for FASTQ files and the updated fast5 files.               |
| `--num_callers <INT>`  | Number of parallel base-calling threads to use.                             |
| `--recursive`          | Traverses input subdirectories to find all fast5 files.                     |
| `--fast5_out`          | **Crucial flag.** Ensures base-calling results are written back to fast5 files. |
| `--config <FILE>`      | Specifies the configuration for high-accuracy RNA base-calling.             |

### 4. Re-squiggle with Tombo

Tombo's `resquiggle` command aligns the raw electronic signal events to a reference genome or transcriptome. This step is critical for accurately mapping signals to specific genomic positions.

```bash
tombo resquiggle   /path/to/workspace   /path/to/reference.fa   --rna   --overwrite   --processes 50   --corrected-group RawGenomeCorrected_001   --basecall-group Basecall_1D_001
```

| Option                    | Purpose                                                                                                                              |
| :------------------------ | :----------------------------------------------------------------------------------------------------------------------------------- |
| **Positional 1**          | Workspace directory containing the base-called single-fast5 files from the previous step.                                            |
| **Positional 2**          | The reference transcriptome in FASTA format.                                                                               |
| `--rna`                   | Informs Tombo to use RNA-specific models and expectations for signal alignment.                                                      |
| `--overwrite`             | If the command was run before, this will overwrite the previous Tombo output within the fast5 files.                                |
| `--processes <INT>`       | Number of worker processes for parallel execution.                                                                                   |
| `--corrected-group <STR>` | **Important.** The name of the group within the fast5 file where Tombo will store the re-squiggled alignment data. This name is needed for feature extraction. |
| `--basecall-group <STR>`  | The name of the group within the fast5 file where Guppy stored its base calls. This must match the output from Guppy. `Basecall_1D_001` is a common default. |

### 5. Map Reads and Generate Error Profiles

This series of commands aligns the base-called reads to the reference, filters them, and generates a detailed TSV file that describes matches, mismatches, and indels for each read.

```bash
# 1. Concatenate all FASTQ files into one
cat /path/to/fast5_guppy/*.fastq > test.fastq

# 2. Align reads, convert to BAM, and sort
minimap2 -t 30 -ax map-ont ref.transcript.fa test.fastq |   samtools view -hSb |   samtools sort -@ 30 -o test.bam

# 3. Index the BAM file
samtools index test.bam

# 4. Generate a detailed error profile in TSV format
samtools view -h -F 3844 test.bam |   java -jar sam2tsv.jar -R ref.transcript.fa > test.tsv
```

* **`minimap2`**: A fast aligner optimized for noisy long-read data. `-ax map-ont` is a preset for mapping Oxford Nanopore reads.  
* **`samtools view -F 3844`**: This filter excludes unmapped, secondary, supplementary, QC-fail and duplicate flags. It does not apply a numerical MAPQ threshold.  
* **`sam2tsv.jar`**: A tool that converts SAM/BAM format to a detailed TSV, which is used in the next step to guide feature extraction.

### 6. Split Error Profiles for Parallel Processing

These `awk` commands normalize the master `test.tsv` column layout and split it into smaller files, one for each read. This allows for massive parallelization in the feature extraction step.

```bash
mkdir -p test/tmp
# Normalize current 10-column sam2tsv output to the legacy 9-column layout.
# Existing 9-column output is retained; comment/header lines are skipped.
awk 'BEGIN {FS=OFS="\t"}
  /^#/ {next}
  NF==10 {print $1,$2,$4,$5,$6,$7,$8,$9,$10; next}
  NF==9 {print; next}
  {print "Unexpected sam2tsv column count at line " NR > "/dev/stderr"; exit 1}
' test.tsv > test.errors.tsv
awk 'BEGIN {FS=OFS="\t"}
  {file="test/tmp/" $1 ".txt"; print >> file; close(file)}
' test.errors.tsv
```

* **How it works**: The commands retain the legacy 9-column layout expected by the extractor and save rows by read ID in `test/tmp/<read_id>.txt`. The converter's original CIGAR operation encoding is retained; see the [RNA002 guide](docs/RNA002.md#5-sequence-alignment-and-basecall-error-profiles) for version-specific details.

### 7. Feature Extraction

This is the core script that extracts signal features, k-mers, and quality information for each potential m6A site (defined by the DRACH motif).

```bash
python MultiNano-main/MultiNano/scripts/extract.py   -i /path/to/workspace   -o test/features/   --errors_dir test/tmp/   --corrected_group RawGenomeCorrected_001   --w_is_dir yes   -k 11   -s 65   -n 30
```

| Option                   | Purpose                                                                                                                                    |
| :----------------------- | :----------------------------------------------------------------------------------------------------------------------------------------- |
| `-i <DIR>`               | Path to the directory containing the re-squiggled fast5 files.                                                                             |
| `-o <PATH>`              | Output path. Since `--w_is_dir` is set, this will be a directory where feature files are saved.                                            |
| `--errors_dir <DIR>`     | Path to the directory containing the per-read error profiles (`.txt` files) created in the previous step.                                 |
| `--corrected_group <STR>`| **Must match** the group name used in the `tombo resquiggle` command (`RawGenomeCorrected_001`). This tells the script where to find the signal data. |
| `--w_is_dir <yes/no>`    | If `yes`, treats the output path as a directory and saves features in batches to multiple files, which is efficient for large datasets.     |
| `-k <INT>`               | **Stored context length**. Use 11 bases for the current loaders; the model selects the center 5 bases. Must be an odd number.       |
| `-s <INT>`               | **Signal length**. The number of raw signal values to extract for each base. The script will pad or sample the signals to meet this fixed length. |
| `-n <INT>`               | Number of parallel processes to use for feature extraction.                                                                                |

### 8. Aggregate Read-Level to Site-Level Features

The final pre-processing step aggregates the features from all individual reads into a single entry for each genomic site.

```bash
# 1. Sort all feature files by genomic location (chromosome, position)
sort -k1,1 -k2,2n -k5,5 -T./ --parallel=30 -S30G test/features/* > test.features.sort.tsv

# 2. Aggregate the sorted features
python MultiNano-main/MultiNano/scripts/aggre_features_to_site_level.py   --input test.features.sort.tsv   --output test.features.sort.aggre.tsv --mlabel -1

# 3. Filter for sites with a minimum read coverage of 20
awk 'BEGIN{ FS=OFS="	" } $4>=20 {print $0}' test.features.sort.aggre.tsv > test.features.sort.aggre.c20.tsv
```

* **`sort`**: Sorting is essential to group all reads covering the same site together. `-k1,1 -k2,2n` sorts by chromosome and then numerically by position.  
* **`aggre_features_to_site_level.py`**: This script iterates through the sorted file and combines all feature lines corresponding to the same site into a single, aggregated line.  
* **`awk '$4>=20'`**: A common quality control step to retain sites with at least 20 feature rows. The original RNA002 aggregator does not deduplicate read IDs; check unique read-site rows before interpreting this as independent read coverage.

Run sorting, aggregation and filtering sequentially. `--mlabel -1` keeps missing labels unknown for prediction; measured labels in labelled inputs are retained. Keep complete 11-base contexts for the current loaders, as described in the [RNA002 guide](docs/RNA002.md).

-----

## Data Pre-processing Pipeline (RNA004)

RNA004 uses the simplified `RNA004/` package alongside the original RNA002 code. The workflow converts raw signals and matching PASS reads into read-level and site-level features through f5c event alignment. It does not require Tombo corrected groups or per-read sam2tsv files.

### A. Set Up the RNA004 Environment

```bash
conda env create -f RNA004/environment.yml
conda activate MultiNano-RNA004
```

This is a separate preprocessing environment. Use the original `MultiNano` environment for the prediction and training commands below. See [validation details](RNA004/VALIDATION.md) for the tested scope; the environment file specifies dependency ranges rather than an exact validated lock.

### B. Prepare Signals and PASS Reads

Use existing single- or multi-read FAST5 directly. For POD5 input, convert the signal container:

```bash
pod5 convert to_fast5 /data/rna004/pod5/*.pod5 --output /data/rna004/fast5
```

Reuse the matching PASS FASTQ when available. If basecalling is needed, use Dorado with an RNA004 model. The [RNA004 guide](RNA004/README.md#3-prepare-matching-pass-fastq) includes the command and explains how to record the model version and PASS threshold. Signal and FASTQ read IDs must match.

### C. Align Reads and Extract Features

Use a sense-oriented transcript or synthetic-construct reference. Given FAST5 and matching PASS FASTQ, the combined script runs minimap2/samtools, f5c event alignment, read-feature extraction, sorting and site aggregation:

```bash
THREADS=16 MIN_MAPQ=20 SORT_MEMORY=4G \
  bash RNA004/run_pipeline.sh \
  /data/rna004/fast5 /data/rna004/pass.fastq \
  /data/reference/transcripts.fa /data/results/sample_rna004
```

The output directory must be new or empty. This processes the complete eligible input, without a 2,000-row probe limit. For the historical synthetic-construct workflow, set `MIN_MAPQ=0` explicitly.

| File / setting | Purpose |
| :--- | :--- |
| `RNA004/scripts/extract.py` | Read-level extraction from f5c event indices, SAM and raw FAST5 |
| `RNA004/scripts/rna004_schema.py` | Signal normalization, event features and CIGAR error mapping |
| `RNA004/models/rna004.nucleotide.5mer.model` | Required external **5-mer** pore model for f5c |
| `THREADS` / `MIN_MAPQ` | Alignment threads and minimum mapping quality |
| `SORT_MEMORY` / `SEED` | Sorting memory and deterministic sampling seed |

The included serializer uses event `position + 2` as the 5-mer center. Keep the bundled 5-mer model; f5c's built-in RNA004 9-mer model requires corresponding extraction changes. The input event table is the 15-column `--print-read-names --signal-index` output, without `--samples`. Separate alignment and extraction commands are provided in the [full RNA004 guide](RNA004/README.md#4-align-reads-to-a-sense-reference).

### D. Supply Truth Labels When Available

For measured site labels, add a targets table to the same pipeline:

```bash
bash RNA004/run_pipeline.sh \
  /data/rna004/fast5 /data/rna004/pass.fastq \
  /data/reference/transcripts.fa /data/results/sample_labelled \
  --targets /data/truth/targets.tsv
```

The targets TSV uses `reference`, `position0`, `label` as required headers; coordinates are **0-based**. Optional output-coordinate fields and the original SQLite targets format are also supported. See [the example table](RNA004/examples/targets.tsv). Use `--label 0` or `--label 1` only for synthetic controls with a known uniform label. Unlabelled prediction reads have 16 columns; labelled reads have 17.

### E. Aggregate Sites and Use the Shared Model Interface

The combined script creates these files:

| Output | Contents |
| :--- | :--- |
| `features.read.tsv` | Read-level features; 11-base context, 65 signal samples per base |
| `features.site.tsv` | Site features grouped by reference, position and strand |
| `features.site.c20.tsv` | Sites with at least 20 retained unique reads |
| `pipeline.log` / `tool_versions.txt` | Processing log and tool-version record |

RNA004 site aggregation deduplicates read IDs and retains at most 100 unique reads per site using a fixed seed. Missing site truth uses `-1`, which is an unknown-label placeholder for prediction and must not be used for supervised training or accuracy evaluation.

The output follows the existing MultiNano TSV format and can be passed to the prediction commands below. Format compatibility does not establish that an RNA002 checkpoint is calibrated for RNA004; use a model trained or validated for the relevant chemistry and task. No new trained RNA004 weights are included.

The guide follows the chemistry-specific preprocessing/model separation described by [m6Anet](https://m6anet.readthedocs.io/en/latest/release_notes.html), [f5c](https://hasindu2008.github.io/f5c/docs/commands) and [Dorado](https://software-docs.nanoporetech.com/dorado/latest/models/selection/). Their model outputs are not interchangeable with MultiNano features. See the [parallel guide](docs/PREPROCESSING.md), [RNA004 English guide](RNA004/README.md) or [RNA004 中文指南](RNA004/README.zh-CN.md) for details.

-----

## Prediction Workflow

MultiNano offers several modes for prediction depending on your needs. After preprocessing, activate the original model environment and set the package import path from the repository root:

```bash
conda activate MultiNano
export PYTHONPATH="$PWD/MultiNano-main${PYTHONPATH:+:$PYTHONPATH}"
```

### 9. Site-Level Prediction

This is the standard mode for predicting m6A status directly from aggregated site-level feature files.

```bash
python MultiNano-main/MultiNano/scripts/predict_sl.py     --model /path/to/your/trained_site_model.pt     --input_file /path/to/your/site_features_for_prediction.txt     --output_file /path/to/your/site_predictions.tsv
```

### 10. Read-Level Prediction

If you need to determine the modification status of individual reads, use this mode.

```bash
python MultiNano-main/MultiNano/scripts/predict_rl.py     --model /path/to/your/trained_read_model.pt     --input_file /path/to/your/read_features_for_prediction.txt     --output_file /path/to/your/read_predictions.tsv
```
### 11. modrate rates Prediction

If you need to determine the modification status of individual reads, use this mode.

```bash
python MultiNano-main/MultiNano/scripts/aggregate_modsrate_sites.py \
    -i read_level_preds.txt \
    -o site_level_results.txt \
    --min_coverage 10
```
### 12. Two-Stage Prediction (Site-level with False Positive Control)

This advanced workflow first generates per-read probabilities and then uses a second model to reduce false positives. This is the recommended approach for the highest accuracy.

**Step 1: Generate Primary Predictions**

This script uses a **read-level model** to generate per-read probabilities for each site and then calculates a preliminary site-level score. The output file contains all the per-read probabilities, which are needed for the next step.

```bash
python MultiNano-main/MultiNano/scripts/predict_sl_with_rl.py     --model /path/to/your/trained_read_model.pt     --input_file /path/to/your/site_features_for_prediction.txt     --output_file /path/to/primary_site_predictions.csv
```

| Option          | Purpose                                                                                    |
| :-------------- | :----------------------------------------------------------------------------------------- |
| `--model`       | Path to a **read-level** trained model (`.pt`).                                            |
| `--input_file`  | Aggregated site-level feature file from step 8.                                            |
| `--output_file` | Output `.csv` file containing the site ID, all per-read probabilities, and a primary prediction. |

**Step 2: Refine Predictions and Control False Positives**

This script uses a trained XGBoost model to analyze the *distribution* of read probabilities from the previous step. It acts as a second-stage filter to differentiate true positives from likely false positives.

```bash
python MultiNano-main/MultiNano/FP_control/predict.py     --differentiator-model /path/to/xgboost_differentiator.json     --primary-predictions /path/to/primary_site_predictions.csv     --output /path/to/final_refined_predictions.tsv
```

| Option                   | Purpose                                                                                                                         |
| :----------------------- | :------------------------------------------------------------------------------------------------------------------------------ |
| `--differentiator-model` | Path to a pre-trained XGBoost model (`.json`) designed to identify false positive signatures.                                    |
| `--primary-predictions`  | The output file from the previous `predict_sl_with_rl.py` step, containing the per-read probability distributions.              |
| `--output`               | The final, refined prediction file containing site identifiers and a final binary prediction (1 for modified, 0 for unmodified). |

-----

## Training Workflow

You can also train MultiNano's models from scratch using your own labeled data.

### 13. Train a Site-Level Model

This trains the model that predicts modification status directly from aggregated site-level features.

```bash
python MultiNano-main/MultiNano/scripts/train.py     --train_file /path/to/your/site_train_data.txt     --valid_file /path/to/your/site_val_data.txt     --save_dir results/site_model_checkpoints/     --model_type comb     --epochs 100     --batch_size 64
```

| Option         | Purpose                                                                                     |
| :------------- | :------------------------------------------------------------------------------------------ |
| `--train_file` | Path to the training dataset (aggregated site-level features).                               |
| `--valid_file` | Path to the validation dataset used for monitoring training and early stopping.             |
| `--save_dir`   | Directory where model checkpoints will be saved after each epoch.                           |
| `--model_type` | Specifies the input features to use: `raw_signals`, `basecall` (k-mer), or `comb` (both).   |

### 14. Train a Read-Level Model

This trains the model that predicts modification status for each individual read. This model is required for the two-stage prediction workflow.

```bash
python MultiNano-main/MultiNano/scripts/train_rl.py     --train_file /path/to/your/read_train_data.txt     --valid_file /path/to/your/read_val_data.txt     --save_dir results/read_model_checkpoints/     --model_type comb     --epochs 100     --batch_size 256
```

### 15. Train a False Positive Differentiator Model

This trains the second-stage XGBoost classifier used to reduce false positives. To train it, you need primary prediction results (from `predict_sl_with_rl.py`) on sites that you **know** are true positives and true negatives.

```bash
python MultiNano-main/MultiNano/FP_control/train.py     --positive-samples /path/to/primary_preds_on_true_positives.csv     --negative-samples /path/to/primary_preds_on_true_negatives.csv     --model-out /path/to/save/differentiator.json
```

| Option               | Purpose                                                                                                                                             |
| :------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--positive-samples` | Path to the primary prediction results file generated by running Step 11 on a dataset where all sites are **known to be modified** (label=1).         |
| `--negative-samples` | Path to the primary prediction results file generated by running Step 11 on a dataset where all sites are **known to be unmodified** (label=0).       |
| `--model-out`        | Output path where the trained XGBoost model will be saved in `.json` format.                                                                        |
