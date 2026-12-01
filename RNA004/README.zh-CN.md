# MultiNano RNA004 标准预处理与特征提取

[English guide](README.md) · [RNA002/RNA004 并列指南](../docs/PREPROCESSING.md)

本目录按照 [MultiNano RNA002 的预处理组织方式](https://github.com/zhangjun640/MultiNano)整理 RNA004 流程，代码以原硬盘 `/data3/zj/MultiNano/004` 的正式提取实现为依据。核心任务是：

```text
POD5 / FAST5 + PASS FASTQ
  → minimap2 比对
  → f5c RNA004 5-mer 事件对齐
  → read-level 特征
  → 排序、同位点 read ID 去重和最多 100 reads 抽样
  → site-level 特征
  → coverage ≥ 20 的 c20 文件
```

运行环境为 **Linux / WSL**。路径、输入和标签由参数指定；没有原服务器的硬编码路径。读取级输出保留全部合格 read-site 行，不设置原历史分支的 2,000 条上限。

## 1. 安装环境

```bash
conda env create -f environment.yml
conda activate MultiNano-RNA004
```

`environment.yml` 是整理版的依赖范围，不是原服务器环境的完整锁文件。Dorado 仅在重新 basecall 时需要，另行安装；已保留 PASS FASTQ 时直接复用。

```text
RNA004/
  README.md
  environment.yml
  run_pipeline.sh
  scripts/
    extract.py                         读取级提取入口
    rna004_schema.py                   原信号计算与 CIGAR 错误特征
    aggre_features_to_site_level.py    位点聚合入口
  models/
    rna004.nucleotide.5mer.model       原流程使用的模型
  examples/targets.tsv                 标签/坐标表示例
  SOURCE.json                         来源和改动说明
  VALIDATION.md                       本次验证范围
  validation.json                     验证结果
  LICENSE
```

## 2. 准备原始信号

已有 FAST5 时直接使用，支持递归读取 single-read 和 multi-read FAST5，无需 Tombo corrected group。

仅有 POD5 时，先转换为 FAST5；下面只变换容器格式：

```bash
pod5 convert to_fast5 /data/raw/*.pod5 --output /data/work/fast5/
```

原信号、PASS FASTQ 和比对中的 read ID 必须对应。FAST5 不必内嵌 basecall FASTQ；质量和错误特征来自同一批 PASS FASTQ 的 SAM。

## 3. 准备 PASS FASTQ

有原来的 Dorado PASS FASTQ 时直接进入第 4 步。需要从 POD5 basecall 时，可使用对应的 RNA004 Dorado 模型：

```bash
# 使用本地模型目录；示例与原 HEK293T basecall 记录一致。
# 请将 min-qscore 设置为该批数据既定的 PASS 阈值。
MODEL=/models/rna004_130bps_sup@v5.2.0
PASS_Q=7
dorado basecaller "$MODEL" /data/raw_pod5/ --min-qscore "$PASS_Q" \
  > /data/work/pass.bam
samtools fastq /data/work/pass.bam > /data/work/pass.fastq
```

这里的 `PASS_Q=7` 是命令示例，不表示原来的所有数据集都使用该阈值；复用已有 PASS FASTQ 可以保留原筛选口径。

## 4. 比对到转录本/构建体参考

以下分步命令假设在本目录运行，并使用一个新建的输出目录：

```bash
RAW=/data/work/fast5
READS=/data/work/pass.fastq
REF=/data/reference/transcripts.fa
OUT=/data/results/sample_rna004
THREADS=16
MAPQ=20

mkdir -p "$OUT/tmp"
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

`-F 2308` 排除 unmapped、secondary 和 supplementary。生物数据默认 `MAPQ=20`；合成构建体沿用原流程时使用 `MAPQ=0`。

参考必须是按转录方向书写的转录本或合成构建体序列，提取器只接受同向 `+` 比对。负链基因通过目标表的 `output_strand=-` 输出其基因组链；不能直接把基因组负链比对当作本提取器支持的输入。

## 5. f5c RNA004 信号对齐

```bash
# VBZ 压缩 FAST5 需要可用的 HDF5 插件。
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

必须显式使用附带的 **5-mer 模型**。原提取算法将 f5c `position + 2` 作为事件中心，不能直接换成内置 RNA004 9-mer 模型。输入应为 `--signal-index` 的 **15 列**输出；不加 `--samples`。提取器回到完整原始 read 计算 MAD，不使用 eventalign 的 samples 列作为归一化来源。

## 6. 提取 read-level 特征

### 无标签预测数据

```bash
python scripts/extract.py \
  --eventalign "$OUT/eventalign.tsv" --sam "$OUT/alignments.sam" \
  --reference "$OUT/reference.fa" -i "$RAW" \
  -o "$OUT/features.read.tsv" --min-mapq "$MAPQ" \
  --work-dir "$OUT/tmp"
```

遍历合格的 DRACH 位点，输出 **16 列**。不根据样本名自动赋标签。

### 已有真实标签的数据

```bash
# 支持原项目的 targets.sqlite3，沿用其物理位点输出坐标。
python scripts/extract.py \
  --eventalign "$OUT/eventalign.tsv" --sam "$OUT/alignments.sam" \
  --reference "$OUT/reference.fa" -i "$RAW" \
  -o "$OUT/features.read.tsv" --min-mapq "$MAPQ" \
  --targets /data/truth/targets.sqlite3

# 或者传入带表头的 TSV：--targets /data/truth/targets.tsv
# 已知整样本标签的合成对照可用 --label 0 或 --label 1。
```

有标签时输出 **17 列**。`--targets` 与 `--label` 互斥；生物数据的位点标签应来自测量真值表。示例 `examples/targets.tsv` 仅说明格式：

```text
reference  position0  label  output_reference  output_position0  output_strand
```

实际分隔符为 TAB。前三列必需，后三列可选；省略时保留参考序列 ID、该参考上的 `position0` 和 `+`。可选 `kmer` 列用于核对 11-mer。所有坐标均为 **0-based**。本精简流程接收已建好的真值，不承担 GLORI/GTF 真值构建。

## 7. 排序并聚合为 site-level 特征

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

按 `(reference, position0, strand)` 合并，同位点的 read ID 去重。固定种子默认 `20261104`，保留 BLAKE2b 优先级最小的最多 100 条独立 reads；`--max-reads 0` 保留全部。先保存所有有效位点，再产生覆盖至少 20 条独立 reads 的 c20 文件，不补造低覆盖 reads。重复 read-site 行保留排序后的第一条。

没有真值标签时，位点文件最后一列为 `-1`，仅用于兼容现有 MultiNano 位点解析器的整数列要求；**它是未知标签占位，不能用于监督训练或计算准确率**。有真实标签的输入保留原来的 0/1，不用 `--mlabel` 覆盖。原 RNA002 聚合代码缺失标签时默认写 1，这里改为显式未知，避免把待预测数据当阳性。

## 批处理入口

已有 FAST5、PASS FASTQ 和参考时，第 4–7 步可合并运行：

```bash
# 生物数据、无标签预测
THREADS=16 MIN_MAPQ=20 SORT_MEMORY=4G \
  bash run_pipeline.sh /data/fast5 /data/pass.fastq \
  /data/transcripts.fa /data/results/sample_rna004

# 有标签的位点
bash run_pipeline.sh /data/fast5 /data/pass.fastq \
  /data/transcripts.fa /data/results/sample_labelled \
  --targets /data/truth/targets.sqlite3

# 已知未修饰的合成对照
MIN_MAPQ=0 bash run_pipeline.sh /data/fast5 /data/pass.fastq \
  /data/constructs.fa /data/results/unmodified --label 0
```

`OUTPUT_DIR` 需为空；中间文件、f5c/FASTA 索引、排序临时目录和工具日志均写在其中。`SEED` 可统一修改提取与聚合种子。脚本处理完整输入，不自动限制为 probe，也不自动断点续跑。大数据可分批执行第 4–6 步，再统一排序和聚合所有读取级文件；不要先分别聚合后直接拼接位点文件。SAM 和信号路径以临时 SQLite 索引查询，内存主要来自参考序列和单条 read 的信号/事件。

## 特征定义与格式

沿用原提取代码：

- 上下文为 11-mer，中心 `[3:8]` 为 DRACH；11 个中心位置均需有唯一、连续、与参考一致的事件。
- 整条原始 read 使用 `m=median(raw)`、`s=median(abs(raw-m))/0.6744897501960817`，归一化为 `round((raw-m)/s, 6)`；零或非有限 MAD 的 read 拒绝。
- 每个事件按 `[start_idx:end_idx]` 取信号后反转到参考方向。mean、median、std 和长度均在补零/降采样前计算。
- 每碱基固定 65 点，短事件两端补零，长事件固定散列种子无放回抽样并保留时间顺序。
- 质量、错配、插入和缺失来自原 CIGAR 映射逻辑；插入标记邻接位置，缺失位置质量为 0。它们是逐碱基标记。

读取级无表头：

```text
1–6   reference, position0, strand, transcript_position0, read_id, legacy_flag=t
7     11-mer
8–11  means, medians, stds, original_signal_lengths（各 11 项）
12    signals（11 组，每组 65 点；组内逗号、组间分号）
13–16 qualities, mismatches, insertions, deletions（各 11 项）
17    label（仅在有真值时输出）
```

位点级无表头：

```text
reference<TAB>position0<TAB>strand<TAB>C<TAB>11mer<TAB>blob1...blobC<TAB>label
blob = mean||median||std||lengths||signals||quality||mismatch||insertion||deletion
```

位点行共 `C+6` 列。中心 5-mer 的现有读取级解析形状为 `(73,5)`，位点解析默认抽 20 reads，形状为 `(20,73,5)`。正式位点输入使用 c20；不把旧解析器的低覆盖重复采样当作真实覆盖。保存/解析 73 通道并不意味着训练模型实际使用每一个通道。

本次只整理代码并做有限验证；生产 f5c 对齐、全量特征提取和训练执行状态见 `VALIDATION.md`。历史归档未包含在本仓库中，当前目录可独立复制使用。

参考：[MultiNano](https://github.com/zhangjun640/MultiNano)、[f5c commands](https://hasindu2008.github.io/f5c/docs/commands)、[f5c output](https://hasindu2008.github.io/f5c/docs/output)、[POD5 conversion](https://github.com/nanoporetech/pod5-file-format/blob/master/python/pod5/README.md)。
