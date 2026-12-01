#!/usr/bin/env python3
"""Aggregate sorted read features with read-ID deduplication and a fixed cap."""
from __future__ import annotations

import argparse
import gzip
import heapq
import json
import os
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from rna004_schema import priority


def aggregate(args):
    destinations = [args.output] + ([args.output_c20] if args.output_c20 else [])
    if len({p.resolve() for p in destinations}) != len(destinations):
        raise ValueError("site and c20 outputs must be different files")
    if any(path.exists() for path in destinations):
        raise FileExistsError("choose new output files")
    counts = Counter()
    temporary_files = []
    try:
        with ExitStack() as stack:
            streams = []
            for path in destinations:
                path.parent.mkdir(parents=True, exist_ok=True)
                handle = stack.enter_context(tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", newline="\n", prefix=path.name + ".",
                    suffix=".partial", dir=path.parent, delete=False))
                streams.append(handle)
                temporary_files.append(Path(handle.name))
            opener = gzip.open if str(args.input).endswith(".gz") else open
            source = stack.enter_context(opener(args.input, "rt", encoding="utf-8"))
            current_site = None
            current_context = current_label = previous_read = None
            previous_key = None
            heap = []
            unique_reads = 0

            def flush():
                if current_site is None:
                    return
                selected = sorted(heap, key=lambda item: (-item[0], item[1]))
                if unique_reads < args.min_coverage:
                    counts["sites_below_min_coverage"] += 1
                    return
                coverage = len(selected)
                row = list(current_site[:1]) + [str(current_site[1]), current_site[2],
                                                str(coverage), current_context]
                row += [item[2] for item in selected] + [current_label]
                line = "\t".join(row) + "\n"
                streams[0].write(line)
                if args.output_c20 and coverage >= 20:
                    streams[1].write(line)
                    counts["site_rows_c20"] += 1
                counts["site_rows"] += 1
                counts["retained_site_reads"] += coverage

            for line_no, line in enumerate(source, 1):
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) not in (16, 17):
                    raise ValueError(f"expected 16/17 read columns at line {line_no}")
                ref, pos, strand = fields[:3]
                if int(pos) < 0 or strand not in ("+", "-") or len(fields[6]) != 11:
                    raise ValueError(f"invalid site/context at line {line_no}")
                site = (ref, int(pos), strand)
                key = site + (fields[4],)
                if previous_key is not None and key < previous_key:
                    raise ValueError("input must be sorted by reference, numeric position, strand, read ID")
                previous_key = key
                label = fields[16] if len(fields) == 17 else str(args.mlabel)
                if label not in ("-1", "0", "1"):
                    raise ValueError(f"invalid label at line {line_no}: {label}")
                if site != current_site:
                    flush()
                    current_site = site
                    current_context, current_label = fields[6], label
                    previous_read, heap, unique_reads = None, [], 0
                if fields[6] != current_context or label != current_label:
                    raise ValueError(f"inconsistent kmer/label for physical site: {site}")
                counts["input_rows"] += 1
                read_id = fields[4]
                if read_id == previous_read:
                    counts["duplicate_read_site_rows"] += 1
                    continue
                previous_read = read_id
                unique_reads += 1
                rank = priority(args.seed, read_id)
                item = (-rank, read_id, "||".join(fields[7:16]))
                if args.max_reads == 0:
                    heap.append(item)
                elif len(heap) < args.max_reads:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
            flush()
        for temporary, destination in zip(temporary_files, destinations):
            os.replace(temporary, destination)
        temporary_files = []
    finally:
        for path in temporary_files:
            if path.exists():
                path.unlink()
    summary = dict(counts=counts, max_reads=args.max_reads, seed=args.seed,
                   min_coverage=args.min_coverage, missing_label=args.mlabel)
    args.output.with_suffix(args.output.suffix + ".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-c20", type=Path, help="also write sites with >=20 retained unique reads")
    parser.add_argument("--max-reads", type=int, default=100, help="per-site cap; 0 keeps all unique reads")
    parser.add_argument("--min-coverage", type=int, default=1)
    parser.add_argument("--mlabel", type=int, choices=(-1, 0, 1), default=-1,
                        help="-1 is an unknown-label placeholder for prediction, never truth")
    parser.add_argument("--seed", type=int, default=20261104)
    args = parser.parse_args()
    if args.max_reads < 0 or args.min_coverage < 1:
        parser.error("max-reads must be >=0 and min-coverage >=1")
    if args.output_c20 and 0 < args.max_reads < 20:
        parser.error("c20 output requires max-reads=0 or >=20")
    aggregate(args)


if __name__ == "__main__":
    main()
