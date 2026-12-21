#!/usr/bin/env python3
"""Generate PCAP-derived feature-only source evidence on the machine with PCAPs.

Usage from framework root:
  python -B src/scripts/export_ciciomt2024_feature_evidence.py \
    --collection-root /local/production-v2 \
    --output-root runs/feature_evidence_ciciomt2024

Exports the complete registered population exactly once, independent of seed.
Only copy the resulting directory, Parquet and registered metadata to the
feature-space cluster. Problem-space paths still require the shard PCAPs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.ciciomt2024 import SequenceParquetDataset
from data.feature_evidence import export_feature_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--progress-every', type=int, default=10_000)
    args = parser.parse_args()
    if args.progress_every < 0:
        parser.error('--progress-every must be nonnegative')
    with SequenceParquetDataset(
        collection_root=args.collection_root.resolve(strict=True),
        split_seed=1,  # Existing qualified seed, used only to load normalization.
        label_column='LABEL', group_column='Group_ID', benign_string='benign',
        task_mode='multiclass', require_explicit_normalization=True,
        flatten=False,
    ) as dataset:
        manifest = export_feature_evidence(dataset, args.output_root,
                                           progress_every=args.progress_every)
    print('Completed PCAP-derived feature evidence:',
          Path(args.output_root).expanduser().absolute(), flush=True)
    print('Registered rows:', manifest['identity']['rows'], flush=True)


if __name__ == '__main__':
    main()
