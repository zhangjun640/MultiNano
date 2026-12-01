#!/usr/bin/env bash
# Usage: bash run_pipeline.sh FAST5_DIR PASS_FASTQ REFERENCE_FASTA OUTPUT_DIR [extract options]
set -euo pipefail
export LC_ALL=C

if (( $# < 4 )); then
    printf '%s\n' 'Usage: bash run_pipeline.sh FAST5_DIR PASS_FASTQ REFERENCE_FASTA OUTPUT_DIR [--targets FILE | --label 0/1]'
    exit 2
fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
raw_dir="$(realpath -- "$1")"
fastq="$(realpath -- "$2")"
reference="$(realpath -- "$3")"
output="$(realpath -m -- "$4")"
shift 4
extract_options=()
while (( $# )); do
    case "$1" in
        --targets|--label)
            (( $# >= 2 )) || { printf 'Missing value: %s\n' "$1" >&2; exit 2; }
            extract_options+=("$1" "$2")
            shift 2
            ;;
        *) printf 'Unsupported pipeline option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
threads="${THREADS:-16}"
mapq="${MIN_MAPQ:-20}"
seed="${SEED:-20261104}"
sort_memory="${SORT_MEMORY:-4G}"
model="$root/models/rna004.nucleotide.5mer.model"
[[ -d "$raw_dir" && -f "$fastq" && -f "$reference" && -f "$model" ]] || {
    printf '%s\n' 'Missing FAST5 directory, FASTQ, reference, or bundled 5-mer model.' >&2; exit 1;
}
for tool in python minimap2 samtools f5c sort gzip; do
    command -v "$tool" >/dev/null || { printf 'Missing command: %s\n' "$tool" >&2; exit 1; }
done
if [[ -e "$output" ]] && [[ ! -d "$output" || -n "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    printf '%s\n' 'Choose an empty output directory.' >&2
    exit 1
fi
mkdir -p -- "$output/tmp"
exec > >(tee "$output/pipeline.log") 2>&1
if [[ -z "${HDF5_PLUGIN_PATH:-}" ]]; then
    HDF5_PLUGIN_PATH="$(python -c 'import pathlib,ont_fast5_api; print(pathlib.Path(ont_fast5_api.__file__).parent / "vbz_plugin")')"
    export HDF5_PLUGIN_PATH
fi
{
    date -Is
    python --version
    minimap2 --version
    samtools --version
    f5c --version
    printf 'THREADS=%s\nMIN_MAPQ=%s\nSEED=%s\nSORT_MEMORY=%s\n' "$threads" "$mapq" "$seed" "$sort_memory"
} > "$output/tool_versions.txt" 2>&1

# Write indices beside local copies/symlinks, leaving source input files untouched.
if [[ "$fastq" == *.gz ]]; then
    gzip -cd -- "$fastq" > "$output/reads.fastq"
else
    cp -- "$fastq" "$output/reads.fastq"
fi
ln -s -- "$reference" "$output/reference.fa"
samtools faidx "$output/reference.fa"
minimap2 -t "$threads" -ax map-ont --MD "$output/reference.fa" "$output/reads.fastq" \
    | samtools view -bh -F 2308 - \
    | samtools sort -@ "$threads" -o "$output/reads.bam" -
samtools quickcheck -v "$output/reads.bam"
samtools index "$output/reads.bam"
samtools view -h "$output/reads.bam" > "$output/alignments.sam"
f5c index -t "$threads" -d "$raw_dir" "$output/reads.fastq"
f5c eventalign --rna --pore rna004 --min-mapq "$mapq" \
    --collapse-events --print-read-names --signal-index --min-recalib-events 50 \
    --kmer-model "$model" -t "$threads" --iop 4 \
    -b "$output/reads.bam" -r "$output/reads.fastq" -g "$output/reference.fa" \
    -o "$output/eventalign.tsv"
python "$root/scripts/extract.py" \
    --eventalign "$output/eventalign.tsv" --sam "$output/alignments.sam" \
    --reference "$output/reference.fa" -i "$raw_dir" \
    -o "$output/features.read.tsv" --min-mapq "$mapq" --seed "$seed" \
    --work-dir "$output/tmp" "${extract_options[@]}"
sort -t $'\t' -k1,1 -k2,2n -k3,3 -k5,5 --parallel="$threads" \
    -S "$sort_memory" -T "$output/tmp" "$output/features.read.tsv" \
    > "$output/features.read.sorted.tsv"
python "$root/scripts/aggre_features_to_site_level.py" \
    --input "$output/features.read.sorted.tsv" --output "$output/features.site.tsv" \
    --output-c20 "$output/features.site.c20.tsv" --max-reads 100 --seed "$seed"
printf '%s\n' 'Completed: features.read.tsv, features.site.tsv, features.site.c20.tsv'
