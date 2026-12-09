"""Read immutable curated PCAP occurrences through the registered locator.

The on-disk locator and crosswalk formats are unchanged. Only requested rows
are decoded; opening a shard verifies its file commitments before random reads.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct
from typing import Iterator

import numpy as np

CROSS = struct.Struct('<IIQII')
LOW = (1 << 32) - 1
ORD = (1 << 25) - 1
Record = tuple[int, int, int, int, bytes, bytes, bytes]


def require(ok, message):
    if not ok:
        raise ValueError('HOLD: ' + message)


def sha(path):
    require(path.is_file() and not path.is_symlink(), 'regular input ' + str(path))
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned(path, digest):
    require(sha(path) == digest, 'commitment ' + str(path))
    return path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_path(root, relative):
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts, 'unsafe manifest path')
    path = root / rel
    require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
            and path.is_file(), 'unsafe/missing product')
    return path


def ro(path):
    require(not any(Path(str(path) + suffix).exists()
                    for suffix in ('-wal', '-journal', '-shm')), 'SQLite sidecar')
    connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    connection.execute('PRAGMA query_only=ON')
    return connection


def header_parser(header):
    require(len(header) == 24 and header[:4] in (b'\xd4\xc3\xb2\xa1', b'\xa1\xb2\xc3\xd4'),
            'unsupported PCAP magic/precision')
    return struct.Struct(('<' if header[:4] == b'\xd4\xc3\xb2\xa1' else '>') + 'IIII')


def locator(src, ordinal, offset):
    require(0 <= src < 64 and 0 <= ordinal <= ORD and 24 <= offset <= LOW, 'locator range')
    return (src << 57) | (ordinal << 32) | offset


def unlocator(value):
    value = int(value)
    require(0 < value < 1 << 63 and (value & LOW) >= 24, 'invalid locator')
    return value >> 57, (value >> 32) & ORD, value & LOW


class Collection:
    """Resolve frozen row or stable ID to original provenance and curated bytes.

    Callers supply independently trusted collection and index receipt hashes.
    Hash verification is not a production authentication or replay guarantee.
    """

    def __init__(self, prod, manifest_hash, index_receipt_hash):
        self.prod = Path(prod).resolve()
        self.opened = {}
        self.offsets = self.index = self.db = None
        self.closed = False
        try:
            self.m = read_json(pinned(checked_path(self.prod, 'manifests/PCAP_COLLECTION.json'),
                                      manifest_hash))
            self.ir = read_json(pinned(checked_path(self.prod, 'qualification/lookup/INDEX_RECEIPT.json'),
                                       index_receipt_hash))
            require(self.ir['collection_sha256'] == manifest_hash and
                    self.ir['selection_sha256'] == self.m['selection_db_sha256'], 'index binding')
            offsets_path = checked_path(self.prod, 'qualification/lookup/row-offsets.npy')
            index_path = checked_path(self.prod, 'qualification/lookup/occurrence-locators.bin')
            rows, records = self.m['totals']['flows'], self.m['totals']['records']
            require(index_path.stat().st_size == 8 * records, 'index byte extent')
            self.offsets = np.load(pinned(offsets_path, self.ir['offsets_sha256']),
                                   allow_pickle=False, mmap_mode='r')
            self.index = np.memmap(pinned(index_path, self.ir['index_sha256']),
                                   dtype='<u8', mode='r')
            require(self.offsets.shape == (rows + 1,) and self.offsets.dtype == np.dtype('<u8')
                    and int(self.offsets[0]) == 0 and int(self.offsets[-1]) == len(self.index) == records,
                    'index dimensions')
            self.db = ro(pinned(checked_path(self.prod, 'provenance/selected-population.private.sqlite'),
                                self.m['selection_db_sha256']))
            shards = [s for f in self.m['families'].values() for s in f['shards']]
            self.shards = {s['source_index']: s for s in shards}
            require(len(self.shards) == len(shards) and all(0 <= s < 64 for s in self.shards),
                    'duplicate/out-of-range shard identity')
        except BaseException:
            self.close()
            raise

    def _ensure_open(self):
        require(not self.closed, 'collection closed')

    def row_for_id(self, sid):
        self._ensure_open()
        require(isinstance(sid, str) and len(sid) == 64, 'stable id')
        try:
            raw_id = bytes.fromhex(sid)
        except ValueError as exc:
            raise ValueError('HOLD: stable id') from exc
        require(raw_id.hex() == sid, 'stable id must be canonical hex')
        rows = self.db.execute('SELECT row_index FROM selected WHERE stable_source_id=?',
                               (raw_id,)).fetchall()
        require(len(rows) == 1, 'stable ID not unique/present')
        return rows[0][0]

    def flow_metadata(self, row):
        self._ensure_open()
        require(type(row) is int and 0 <= row < len(self.offsets) - 1, 'row range')
        self.db.row_factory = sqlite3.Row
        try:
            rows = self.db.execute('SELECT row_index, stable_source_id, group_hash, observed_count, '
                                   'original_source_hash, first_ordinal, first_us, last_us, scenario, '
                                   'record_bytes FROM selected WHERE row_index=?', (row,)).fetchall()
        finally:
            self.db.row_factory = None
        require(len(rows) == 1, 'selection row not unique/present')
        return dict(rows[0])

    def _shard(self, src):
        self._ensure_open()
        if src not in self.opened:
            require(src in self.shards, 'unknown locator shard')
            shard = self.shards[src]
            path = pinned(checked_path(self.prod, shard['pcap_path']), shard['pcap_sha256'])
            walk = pinned(checked_path(self.prod, shard['crosswalk_path']), shard['crosswalk_sha256'])
            require(path.stat().st_size == shard['pcap_bytes'] and
                    walk.stat().st_size == shard['crosswalk_bytes'] == CROSS.size * shard['records'],
                    'shard extent')
            f = path.open('rb')
            g = None
            try:
                g = walk.open('rb')
                header = f.read(24)
                require(header.hex() == shard['global_header_hex'], 'header mismatch')
                self.opened[src] = (f, g, header_parser(header), header)
            except BaseException:
                f.close()
                if g is not None:
                    g.close()
                raise
        return self.opened[src]

    def iter_records(self, row, limit=None) -> Iterator[Record]:
        self._ensure_open()
        require(type(row) is int and 0 <= row < len(self.offsets) - 1, 'row range')
        start, stop = map(int, self.offsets[row:row+2])
        require(0 <= start < stop <= len(self.index), 'row offset range')
        count = stop - start
        require(limit is None or type(limit) is int and limit >= 0, 'limit')
        end = count if limit is None else min(count, limit)
        for position in range(end):
            src, ordinal, offset = unlocator(self.index[start + position])
            require(src in self.shards, 'unknown locator shard')
            shard = self.shards[src]
            require(ordinal < shard['records'] and offset + 16 <= shard['pcap_bytes'],
                    'locator outside shard')
            f, g, parser, header = self._shard(src)
            cross = os.pread(g.fileno(), CROSS.size, ordinal * CROSS.size)
            require(len(cross) == CROSS.size, 'crosswalk short')
            si, original, original_offset, r, k = CROSS.unpack(cross)
            require((si, r, k) == (src, row, position), 'locator crosswalk membership')
            record = os.pread(f.fileno(), 16, offset)
            require(len(record) == 16, 'record header short')
            seconds, fraction, captured, original_length = parser.unpack(record)
            require(fraction < 1000000 and captured <= original_length and
                    offset + 16 + captured <= shard['pcap_bytes'], 'record range')
            raw = os.pread(f.fileno(), captured, offset + 16)
            require(len(raw) == captured, 'record body short')
            yield (src, original, original_offset, seconds * 1000000 + fraction, header, record, raw)

    def iter_flow(self, sid):
        return self.iter_records(self.row_for_id(sid))

    def close(self):
        if self.closed:
            return
        self.closed = True
        for f, g, _, _ in self.opened.values():
            f.close()
            g.close()
        self.opened.clear()
        if self.db is not None:
            self.db.close()
        for array in (self.index, self.offsets):
            if isinstance(array, np.memmap):
                array._mmap.close()

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *args):
        self.close()
