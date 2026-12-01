"""MultiNano RNA004 serialization and reproducible bounded sampling.

Storage: 11 bases, 65 current samples per base, 16 columns plus optional label.
f5c event position is a 5-mer START; its signal is assigned to position + 2.
Output site coordinates are explicitly 0-based; NC_GLORI input is 1-based.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass
class Alignment:
    contig: str
    strand: str
    reference_start: int
    sequence: str
    qualities: bytes
    cigar: list[tuple[int, str]]

    @property
    def transcript_id(self) -> str:
        """Return the versioned ENST ID used by the RNA002/002 TSV schema."""
        return self.contig.split("|", 1)[0]

    def map_reference(
        self,
    ) -> tuple[dict[int, tuple[str, int]], set[int], set[int], set[int]]:
        """Build one read's reference map on demand to bound chunk memory."""
        bases: dict[int, tuple[str, int]] = {}
        insertions: set[int] = set()
        deletions: set[int] = set()
        covered: set[int] = set()
        ref_pos = self.reference_start
        query_pos = 0
        for size, op in self.cigar:
            if op in "M=X":
                for offset in range(size):
                    q = query_pos + offset
                    base = self.sequence[q].upper().replace("U", "T")
                    bases[ref_pos + offset] = (base, self.qualities[q])
                    covered.add(ref_pos + offset)
                ref_pos += size
                query_pos += size
            elif op == "I":
                if ref_pos > 0:
                    insertions.add(ref_pos - 1)
                insertions.add(ref_pos)
                query_pos += size
            elif op in "DN":
                deletions.update(range(ref_pos, ref_pos + size))
                covered.update(range(ref_pos, ref_pos + size))
                ref_pos += size
            elif op == "S":
                query_pos += size
            elif op in "HP":
                continue
        return bases, insertions, deletions, covered



def drach(s: str) -> bool:
    return len(s) == 5 and s[0] in 'AGT' and s[1] in 'AG' and s[2] == 'A' and s[3] == 'C' and s[4] in 'ACT'


def priority(*items) -> int:
    return int.from_bytes(hashlib.blake2b('\0'.join(map(str, items)).encode(), digest_size=8).digest(), 'big')


def fixed_signal(x: np.ndarray, seed: int) -> list[float]:
    if len(x) > 65:
        idx = np.sort(np.random.default_rng(seed).choice(len(x), 65, replace=False))
        x = x[idx]
    if len(x) < 65:
        n = 65-len(x)
        x = np.pad(x, (n//2, n-n//2))
    return np.round(x, 6).tolist()


def raw_signal(path: Path) -> tuple[np.ndarray, np.ndarray]:
    source, node = path if isinstance(path, tuple) else (path, None)
    with h5py.File(source, 'r') as h:
        dataset = h[node] if node else next(iter(h['Raw/Reads'].values()))['Signal']
        raw = dataset[()].astype(np.float64)
    # Median/MAD normalization is invariant under the positive affine ADC->pA
    # calibration. Use the complete read, as the RNA002 extractor does.
    median = np.median(raw)
    scale = np.median(np.abs(raw-median)) / 0.6744897501960817
    if not np.isfinite(scale) or scale == 0:
        raise ValueError(f'constant/nonfinite raw current: {path}')
    return raw, np.round((raw-median)/scale, 6)


def serialize_event_read(read_id, event_rows, alignment, fast5, reference, targets, emit, counts, seed=20261104):
    """Emit only exact requested reference sites, using raw event-index windows.

    targets maps (transcript/reference, position0) to a metadata dictionary.
    Antisense alignments to a transcriptome are rejected rather than assigned
    a sense-transcript truth label. Reverse genomic genes are represented by
    forward-oriented transcript reference sequences and genomic strand '-'.
    """
    if alignment.strand != '+':
        counts['antisense_transcript_alignments'] += 1
        return
    ref = reference[alignment.transcript_id]
    events = {}
    ambiguous = set()
    for fields in event_rows:
        pos = int(fields[1])
        if fields[0].split('|', 1)[0] != alignment.transcript_id:
            counts['event_wrong_reference'] += 1
            continue
        if fields[2] != ref[pos:pos+5]:
            raise ValueError(f'f5c reference kmer mismatch {read_id} {pos}')
        center = pos+2
        if center in ambiguous:
            continue
        if center in events:
            del events[center]
            ambiguous.add(center)
            counts['duplicate_event_positions'] += 1
        else:
            events[center] = (int(fields[13]), int(fields[14]))
    wanted = sorted(p for p in events if (alignment.transcript_id, p) in targets)
    if not wanted:
        counts['reads_without_target_events'] += 1
        return
    raw, normalized = raw_signal(fast5)
    base_map, ins, deletion, covered = alignment.map_reference()
    counts['reads_with_target_events'] += 1
    # f5c reports indices into the original chronological signal. Sequence
    # positions increase as raw indices decrease in direct RNA.
    check = sorted(events.items())
    descending = sum(a[1][0] > b[1][0] for a,b in zip(check, check[1:]))
    ascending = sum(a[1][0] < b[1][0] for a,b in zip(check, check[1:]))
    if ascending > descending:
        raise ValueError(f'unexpected RNA signal direction: {read_id}')
    for center in wanted:
        meta = targets[(alignment.transcript_id, center)]
        positions = list(range(center-5, center+6))
        if not all(p in events for p in positions):
            counts['incomplete_event_windows'] += 1
            continue
        kmer = ref[center-5:center+6]
        if len(kmer) != 11 or kmer != meta['kmer'] or kmer[5] != 'A':
            raise ValueError(f'truth context mismatch: {alignment.transcript_id}:{center}')
        if not all(p in covered for p in positions):
            counts['alignment_boundary_windows'] += 1
            continue
        segments=[]
        for p in positions:
            a,b=events[p]
            if not 0 <= a < b <= len(raw):
                raise ValueError(f'event outside raw signal {read_id}: {a}:{b}/{len(raw)}')
            segments.append(normalized[a:b][::-1])
        quals=[]; mismatch=[]; insertion=[]; deletions=[]
        for p in positions:
            item=base_map.get(p)
            quals.append(item[1] if item else 0)
            mismatch.append(int(item is not None and item[0] != ref[p]))
            insertion.append(int(p in ins))
            deletions.append(int(p in deletion or item is None))
        def join(xs): return ','.join(map(str,xs))
        features=[
            join(np.round([np.mean(s) for s in segments],6)),
            join(np.round([np.median(s) for s in segments],6)),
            join(np.round([np.std(s) for s in segments],6)),
            join([len(s) for s in segments]),
            ';'.join(join(fixed_signal(s,priority(seed,read_id,center,i))) for i,s in enumerate(segments)),
            join(quals),join(mismatch),join(insertion),join(deletions)]
        output_id=meta['output_reference']; output_pos=meta['output_position0']; strand=meta['output_strand']
        row=[output_id,str(output_pos),strand,str(center),read_id,'t',kmer]+features
        if meta['label'] is not None:
            row.append(str(meta['label']))
        emit(meta,read_id,priority(seed,read_id),row)
        counts['eligible_read_site_rows'] += 1

