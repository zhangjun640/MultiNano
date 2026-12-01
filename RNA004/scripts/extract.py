#!/usr/bin/env python3
"""Extract MultiNano RNA004 features from f5c signal indices and raw FAST5."""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import os
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

# Respect an existing plugin path; otherwise discover the installed VBZ plugin.
if not os.environ.get("HDF5_PLUGIN_PATH"):
    spec = importlib.util.find_spec("ont_fast5_api")
    if spec and spec.submodule_search_locations:
        plugin = Path(next(iter(spec.submodule_search_locations))) / "vbz_plugin"
        if plugin.is_dir():
            os.environ["HDF5_PLUGIN_PATH"] = str(plugin)

import h5py
from rna004_schema import Alignment, drach, serialize_event_read


def text_open(path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")


def load_fasta(path):
    reference = {}
    name = None
    with text_open(path) as handle:
        for line in handle:
            if line.startswith(">"):
                name = line[1:].split()[0].split("|", 1)[0]
                if name in reference:
                    raise ValueError(f"duplicate normalized FASTA ID: {name}")
                reference[name] = []
            elif line.strip():
                if name is None:
                    raise ValueError("FASTA sequence before first header")
                reference[name].append(line.strip().upper().replace("U", "T"))
    if not reference:
        raise ValueError("empty reference FASTA")
    return {name: "".join(parts) for name, parts in reference.items()}


def load_targets(path, reference):
    """Accept the original targets.sqlite3 or a headered, 0-based TSV."""
    if path is None:
        return None
    targets = {}
    if path.suffix in (".sqlite3", ".sqlite", ".db"):
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            records = [(ref, pos, json.loads(meta)) for ref, pos, meta in
                       db.execute("select reference, position0, metadata from targets")]
    else:
        with text_open(path) as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not {"reference", "position0", "label"} <= set(reader.fieldnames or []):
                raise ValueError("targets TSV needs reference, position0, label headers")
            records = [(row["reference"], int(row["position0"]), row) for row in reader]
    physical = {}
    for ref, pos, meta in records:
        ref = ref.split("|", 1)[0]
        pos = int(pos)
        if ref not in reference or pos < 5 or pos + 5 >= len(reference[ref]):
            raise ValueError(f"target outside reference/context: {ref}:{pos}")
        context = reference[ref][pos - 5:pos + 6]
        if set(context) - set("ACGT") or not drach(context[3:8]):
            raise ValueError(f"target is not an unambiguous DRACH context: {ref}:{pos}")
        if meta.get("kmer") and meta["kmer"] != context:
            raise ValueError(f"target kmer disagrees with reference: {ref}:{pos}")
        label = str(meta["label"])
        if label not in ("0", "1"):
            raise ValueError(f"truth label must be 0/1: {ref}:{pos}")
        output_ref = meta.get("output_reference") or ref
        output_pos = int(meta["output_position0"]) if meta.get("output_position0") not in (None, "") else pos
        strand = meta.get("output_strand") or "+"
        if output_pos < 0 or strand not in ("+", "-"):
            raise ValueError(f"invalid output coordinate: {ref}:{pos}")
        normalized = dict(output_reference=output_ref, output_position0=output_pos,
                          output_strand=strand, kmer=context, label=int(label))
        key = (ref, pos)
        if key in targets and targets[key] != normalized:
            raise ValueError(f"conflicting target: {key}")
        physical_key = (output_ref, output_pos, strand)
        if physical_key in physical and physical[physical_key] != (context, label):
            raise ValueError(f"conflicting physical site: {physical_key}")
        physical[physical_key] = (context, label)
        targets[key] = normalized
    return targets


def parse_alignment(line):
    fields = line.rstrip("\r\n").split("\t")
    if len(fields) < 11:
        raise ValueError("SAM record has fewer than 11 fields")
    rid, flag_s, contig, pos, mapq, cigar = fields[:6]
    flag = int(flag_s)
    if flag & 2308 or contig == "*":
        return rid, int(mapq), None
    seq, qual = fields[9:11]
    operations = re.findall(r"(\d+)([MIDNSHP=X])", cigar)
    if not operations or "".join(n + op for n, op in operations) != cigar:
        raise ValueError(f"invalid CIGAR: {rid}")
    if seq == "*" or (qual != "*" and len(seq) != len(qual)):
        raise ValueError(f"missing sequence or inconsistent quality: {rid}")
    if sum(int(n) for n, op in operations if op in "MIS=X") != len(seq):
        raise ValueError(f"CIGAR/query length mismatch: {rid}")
    quality = bytes(ord(c) - 33 for c in qual) if qual != "*" else bytes(len(seq))
    return rid, int(mapq), Alignment(contig, "-" if flag & 16 else "+", int(pos) - 1,
                                    seq, quality, [(int(n), op) for n, op in operations])


def build_indices(db, sam, fast5_dir, min_mapq, counts):
    """Disk indices keep SAM records and raw-signal paths out of RAM."""
    db.execute("create table alignments(read_id text primary key, sam text) without rowid")
    db.execute("create table signals(read_id text primary key, path text, node text) without rowid")
    db.execute("create table processed(read_id text primary key) without rowid")
    with text_open(sam) as handle:
        for line in handle:
            if not line.strip() or line.startswith("@"):
                continue
            rid, mapq, alignment = parse_alignment(line)
            if alignment is None or mapq < min_mapq:
                counts["sam_filtered_records"] += 1
                continue
            try:
                db.execute("insert into alignments values(?,?)", (rid, line))
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"multiple primary SAM alignments: {rid}") from exc
            counts["primary_alignments"] += 1
    for directory, subdirs, filenames in os.walk(fast5_dir):
        subdirs.sort()
        for filename in sorted(filenames):
            if not filename.endswith(".fast5"):
                continue
            path = (Path(directory) / filename).resolve()
            with h5py.File(path, "r") as handle:
                if "Raw/Reads" in handle:
                    groups = list(handle["Raw/Reads"].values())
                else:
                    groups = [group["Raw"] for group in handle.values()
                              if isinstance(group, h5py.Group) and "Raw/Signal" in group]
                if not groups:
                    raise ValueError(f"no raw signal reads in FAST5: {path}")
                for group in groups:
                    rid = group.attrs["read_id"]
                    rid = rid.decode() if isinstance(rid, bytes) else str(rid)
                    if db.execute("select 1 from alignments where read_id=?", (rid,)).fetchone() is None:
                        continue
                    try:
                        db.execute("insert into signals values(?,?,?)",
                                   (rid, str(path), group["Signal"].name))
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f"duplicate raw read ID: {rid}") from exc
                    counts["indexed_raw_reads"] += 1
            counts["fast5_files"] += 1
    db.commit()
    if not counts["fast5_files"]:
        raise ValueError(f"no FAST5 files: {fast5_dir}")


def extract(args):
    reference = load_fasta(args.reference)
    targets = load_targets(args.targets, reference)
    counts = Counter()
    output = args.output.resolve()
    if not args.fast5_dir.is_dir():
        raise FileNotFoundError(args.fast5_dir)
    if output.exists() or output.with_suffix(output.suffix + ".summary.json").exists():
        raise FileExistsError(f"choose a new output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = args.work_dir.resolve() if args.work_dir else output.parent
    scratch.mkdir(parents=True, exist_ok=True)
    temporary_output = None
    try:
        with tempfile.TemporaryDirectory(prefix="rna004_extract_", dir=scratch) as work:
            with closing(sqlite3.connect(str(Path(work) / "indices.sqlite3"))) as db:
                build_indices(db, args.sam, args.fast5_dir, args.min_mapq, counts)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                                 dir=output.parent, prefix=output.name + ".",
                                                 suffix=".partial", delete=False) as out:
                    temporary_output = Path(out.name)

                    def flush(rid, rows):
                        if rid is None:
                            return
                        try:
                            db.execute("insert into processed values(?)", (rid,))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(f"eventalign read groups are not contiguous: {rid}") from exc
                        counts["eventalign_read_groups"] += 1
                        record = db.execute("select sam from alignments where read_id=?", (rid,)).fetchone()
                        if record is None:
                            counts["event_reads_without_eligible_alignment"] += 1
                            return
                        _, _, alignment = parse_alignment(record[0])
                        if alignment.transcript_id not in reference:
                            raise ValueError(f"SAM reference absent from FASTA: {alignment.contig}")
                        source = db.execute("select path,node from signals where read_id=?", (rid,)).fetchone()
                        if source is None:
                            raise ValueError(f"raw signal missing for aligned event read: {rid}")
                        active_targets = targets
                        if active_targets is None:
                            active_targets = {}
                            seq = reference[alignment.transcript_id]
                            for fields in rows:
                                center = int(fields[1]) + 2
                                if center < 5 or center + 5 >= len(seq):
                                    continue
                                context = seq[center - 5:center + 6]
                                if set(context) <= set("ACGT") and drach(context[3:8]):
                                    active_targets[(alignment.transcript_id, center)] = dict(
                                        output_reference=alignment.transcript_id,
                                        output_position0=center, output_strand="+",
                                        kmer=context, label=args.label)

                        def emit(meta, read_id, rank, row):
                            out.write("\t".join(row) + "\n")

                        serialize_event_read(rid, rows, alignment, source, reference,
                                             active_targets, emit, counts, args.seed)

                    current, rows = None, []
                    with text_open(args.eventalign) as handle:
                        header = next(handle, "").rstrip("\r\n").split("\t")
                        required = {0: "contig", 1: "position", 2: "reference_kmer",
                                    3: "read_name", 13: "start_idx", 14: "end_idx"}
                        if len(header) != 15 or any(header[i] != name for i, name in required.items()):
                            raise ValueError("need 15-column f5c --print-read-names --signal-index; omit --samples")
                        for line_no, line in enumerate(handle, 2):
                            fields = line.rstrip("\r\n").split("\t")
                            if len(fields) != 15 or len(fields[2]) != 5:
                                raise ValueError(f"expected 15 fields and a 5-mer at eventalign line {line_no}")
                            rid = fields[3]
                            if rid != current:
                                flush(current, rows)
                                current, rows = rid, []
                            counts["eventalign_rows"] += 1
                            # Ambiguous events cannot complete a valid 11-base window.
                            if set(fields[2]) - set("ACGT"):
                                counts["ambiguous_reference_events"] += 1
                                continue
                            rows.append(fields)
                        flush(current, rows)
                temporary_output.replace(output)
                temporary_output = None
    finally:
        if temporary_output is not None and temporary_output.exists():
            temporary_output.unlink()
    summary = dict(counts=counts, context_len=11, signals_len=65, seed=args.seed,
                   min_mapq=args.min_mapq, targets=str(args.targets) if args.targets else None,
                   label=args.label, coordinates="0-based", chemistry="RNA004",
                   schema="canonical_raw_read_mad_center_plus2_11x65")
    output.with_suffix(output.suffix + ".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eventalign", type=Path, required=True)
    parser.add_argument("--sam", type=Path, required=True, help="primary SAM from the same reference and FASTQ")
    parser.add_argument("--reference", type=Path, required=True, help="sense transcriptome/construct FASTA")
    parser.add_argument("-i", "--fast5-dir", type=Path, required=True, help="single/multi-read FAST5, recursive")
    parser.add_argument("-o", "--output", type=Path, required=True)
    truth = parser.add_mutually_exclusive_group()
    truth.add_argument("--targets", type=Path, help="original targets.sqlite3 or labelled target TSV")
    truth.add_argument("--label", type=int, choices=(0, 1), help="uniform known label for synthetic controls")
    parser.add_argument("--min-mapq", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--work-dir", type=Path, help="temporary disk index directory; default: output parent")
    args = parser.parse_args()
    if not 0 <= args.min_mapq <= 255:
        parser.error("min-mapq must be between 0 and 255")
    extract(args)


if __name__ == "__main__":
    main()
