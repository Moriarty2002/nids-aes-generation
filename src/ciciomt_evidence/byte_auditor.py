"""P5-B3 reviewer: independently verify byte/flow evidence using only stdlib.

Contract: frozen classic Ethernet measurements and chronological first sender;
this verifies observations, never ownership, attack feasibility or admission.
Unsupported independent decoder coverage raises a review blocker, never passes.
"""
import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import socket
import struct

MAGIC = {'d4c3b2a1': ('<', 10**6), 'a1b2c3d4': ('>', 10**6),
         '4d3cb2a1': ('<', 10**9), 'a1b23c4d': ('>', 10**9)}
PAD = [0., 0., -1., -1., -1., 0.]
FIELDS = ['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL']
GATES = dict(real_admission='REAL_ADMISSION_HOLD', cnn_scoring='CNN_SCORING_NOT_AUTHORIZED',
             native_T30='NOT_RUN', production_authentication='NOT_CERTIFIED',
             physical_certification='NOT_CERTIFIED', active_numerical='COMPATIBILITY_HOLD',
             aggregate='DEFERRED_ORCHESTRATOR', label_verified=False, role_verified=False,
             attack_admitted=False, P6='NOT_IMPLEMENTED', P7='NOT_RUN')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def bits(value):
    return struct.pack('>d', value).hex()


class DecodeIssue(Exception):
    def __init__(self, category, reason):
        self.category, self.reason = category, reason


def issue(reason, category='malformed'):
    raise DecodeIssue(category, reason)


def decode(data):
    """Independent supported Ethernet/direct-IP decoder with explicit issue evidence."""
    if len(data) < 14:
        issue('short_ethernet_header')
    ether = int.from_bytes(data[12:14], 'big')
    ip = 14
    if ether == 0x8100:
        if len(data) < 18:
            issue('short_8021q_header')
        ether, ip = int.from_bytes(data[16:18], 'big'), 18
    if ether == 0x806:
        if len(data)-ip < 8:
            issue('short_arp_header')
        ht, pt, hl, pl = struct.unpack_from('!HHBB', data, ip)
        if not hl or not pl or ((ht, pt) == (1, 0x800) and (hl, pl) != (6, 4)):
            issue('arp_invalid_address_geometry')
        if len(data)-ip < 8+2*(hl+pl):
            issue('short_arp_header')
        if (ht, pt) != (1, 0x800):
            issue('arp_unsupported_layout', 'unsupported_structure')
        src, dst = socket.inet_ntoa(data[ip+14:ip+18]), socket.inet_ntoa(data[ip+24:ip+28])
        return dict(src=src, sport=0, dst=dst, dport=0, proto=146, pl=len(data)-14, win=-1, flg=-1, ttl=0)
    if ether == 0x800:
        if len(data)-ip < 20:
            issue('short_ipv4_header')
        if data[ip] >> 4 != 4:
            issue('ipv4_invalid_version')
        ihl = (data[ip] & 15)*4
        if ihl < 20 or ihl > len(data)-ip:
            issue('ipv4_invalid_ihl')
        length = int.from_bytes(data[ip+2:ip+4], 'big')
        if length < ihl:
            issue('ipv4_total_length_below_header')
        if length > len(data)-ip:
            issue('ipv4_total_length_exceeds_capture')
        if int.from_bytes(data[ip+6:ip+8], 'big') & 0x3fff:
            issue('ipv4_fragment_no_reassembly', 'unsupported_structure')
        ttl, proto = data[ip+8], data[ip+9]
        src, dst = socket.inet_ntoa(data[ip+12:ip+16]), socket.inet_ntoa(data[ip+16:ip+20])
        start, end, transport = ip+ihl, ip+length, proto
        ipv6 = False
    elif ether == 0x86dd:
        if len(data)-ip < 40:
            issue('short_ipv6_header')
        if data[ip] >> 4 != 6:
            issue('ipv6_invalid_version')
        end = ip+40+int.from_bytes(data[ip+4:ip+6], 'big')
        if end > len(data):
            issue('ipv6_payload_length_exceeds_capture')
        proto, ttl, start = data[ip+6], 0, ip+40
        src = socket.inet_ntop(socket.AF_INET6, data[ip+8:ip+24])
        dst = socket.inet_ntop(socket.AF_INET6, data[ip+24:ip+40])
        transport = proto
        ipv6 = True
        extensions = 0
        while transport in (0, 43, 44, 51, 60):
            if transport == 44:
                if end-start < 8:
                    issue('ipv6_extension_truncated')
                issue('ipv6_fragment_no_reassembly', 'unsupported_structure')
            if end-start < 2:
                issue('ipv6_extension_truncated')
            size = (data[start+1]+2)*4 if transport == 51 else (data[start+1]+1)*8
            if transport == 51 and (size < 12 or size % 8):
                issue('ipv6_invalid_ah_length')
            if start+size > end:
                issue('ipv6_extension_truncated')
            if transport in (0, 60):
                pos = start+2
                while pos < start+size:
                    if data[pos] == 0:
                        pos += 1
                    else:
                        if pos+2 > start+size or pos+2+data[pos+1] > start+size:
                            issue('ipv6_option_truncated')
                        pos += 2+data[pos+1]
            transport, start = data[start], start+size
            extensions += 1
        if extensions and transport in (6, 17):
            issue('ipv6_extension_transport_unsupported', 'unsupported_structure')
        if transport in (50, 135, 139, 140) or (extensions and (proto, extensions, transport) != (0, 1, 58)):
            issue('ipv6_extension_chain_unsupported', 'unsupported_structure')
    else:
        issue(f'ethertype_0x{ether:04x}', 'unsupported')
    sport = dport = 0
    win = flg = -1
    size = end-start
    if transport == 6:
        if size < 20:
            issue('short_tcp_header')
        if not 20 <= (data[start+12] >> 4)*4 <= size:
            issue('tcp_invalid_data_offset')
        sport, dport = struct.unpack_from('!HH', data, start)
        win = int.from_bytes(data[start+14:start+16], 'big')
        flg = int.from_bytes(data[start+12:start+14], 'big') & 511
    elif transport == 17:
        if size < 8:
            issue('short_udp_header')
        sport, dport, length = struct.unpack_from('!HHH', data, start)
        if size != length:
            issue('udp_length_mismatch')
    elif transport == 58 and ipv6 and size < 4:
        issue('short_icmpv6_header')
    elif transport == 1 and not ipv6 and size < 4:
        issue('short_icmpv4_header')
    elif transport == 2 and not ipv6 and size < 8:
        issue('short_igmp_header')
    return dict(src=src, sport=sport, dst=dst, dport=dport, proto=proto, pl=len(data)-14, win=win, flg=flg, ttl=ttl)


def audit_ledger(ledger):
    require(ledger['features'] == ['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'], 'exact feature order')
    meta = ledger['capture']
    header = bytes.fromhex(meta['header'])
    endian, resolution = MAGIC[header[:4].hex()]
    major, minor, _, _, snap, network = struct.unpack_from(endian+'HHiIII', header, 4)
    require((major, minor, network) == (2, 4, 1) and snap > 0, 'classic Ethernet header')
    require(meta['endian'] == endian and meta['resolution'] == resolution and meta['snaplen'] == snap and meta['network'] == network and meta['interface'] == 0 and meta['container'] == 'classic-pcap', 'capture metadata')
    require(ledger['features'] == FIELDS, 'feature schema')
    rows, artifact = [], bytearray(header)
    issues, protocols = [], Counter()
    duplicate = Counter()
    for ordinal, entry in enumerate(ledger['entries']):
        r = entry['raw']
        frame = bytes.fromhex(r['frame'])
        sec, frac, cap, orig = r['seconds'], r['fraction'], r['caplen'], r['origlen']
        require(r['ordinal'] == ordinal and r['resolution'] == resolution and frac < resolution and len(frame) == cap <= orig and cap <= snap, 'record geometry')
        require(r['offset'] == len(artifact) and r['frame_sha256'] == sha(frame) and r['ticks'] == sec*resolution+frac, 'record identity')
        canonical = round((sec+frac/1e6)*1e6) if resolution == 10**6 else int(round((Decimal(sec)+Decimal(frac)/Decimal(resolution))*1000000))
        exact = round(Fraction(sec*resolution+frac, resolution)*1000000)
        require((r['canonical_us'], r['exact_us']) == (canonical, exact), 'raw and canonical timestamp')
        qualifiers = (['CAPTURE_TRUNCATION'] if cap != orig else []) + (['CLOCK_QUANTIZATION_DISAGREEMENT'] if canonical != exact else [])
        require(entry['qualifiers'] == qualifiers, 'capture qualifiers')
        require(entry['identity'] == [meta['namespace'], meta['role'], meta['artifact'], ordinal], 'artifact ordinal namespace')
        artifact.extend(struct.pack(endian+'IIII', sec, frac, cap, orig)); artifact.extend(frame)
        duplicate[sha(frame)] += 1
        try:
            d = decode(frame)
            expected = dict(timestamp_us=canonical, ordinal=ordinal, **d, frame_sha256=sha(frame))
            require(entry['decoded'] == expected and entry['issue'] is None, 'independent decoded values')
            protocols[d['proto']] += 1
        except DecodeIssue as e:
            d = None
            require(entry['decoded'] is None and entry['flow'] is None and entry['issue'] == dict(ordinal=ordinal, category=e.category, reason=e.reason), 'independent issue classification')
            issues.append(ordinal)
        rows.append((canonical, d))
    require(len(artifact) <= 32*1024*1024 and len(rows) <= 20000, 'bounded capture limits')
    require(sha(artifact) == meta['artifact'], 'complete artifact hash from observed records')
    order = sorted(range(len(rows)), key=lambda i: (rows[i][0], i))
    require(ledger['order'] == order and ledger['issues'] == issues, 'canonical occurrence order')
    active, flows, expiry = {}, [], {}
    refresh = 0
    for rank, i in enumerate(order):
        require(ledger['entries'][i]['rank'] == rank, 'canonical rank')
        t, d = rows[i]
        if d is None:
            continue
        for key, f in list(active.items()):
            gap = t-rows[f['members'][-1]][0]
            if gap > 60_000_000:
                expiry[f['first']] = dict(trigger=i, gap_us=gap)
                del active[key]
        endpoints = ((d['src'], d['sport']), (d['dst'], d['dport']))
        key = tuple(sorted(endpoints))+(d['proto'],)
        if key not in active:
            f = dict(first=i, members=[], key=key, anchor=endpoints[0])
            active[key] = f; flows.append(f)
        f = active[key]
        if len(f['members']) >= 100 and t-rows[f['members'][99]][0] > 60_000_000:
            refresh += 1
        f['members'].append(i)
    require(len(flows) == len(ledger['flows']), 'natural flow count')
    for f, reported in zip(flows, ledger['flows']):
        ids = f['members']; n = min(len(ids), 20)
        identity = [meta['namespace'], meta['role'], meta['artifact'], ids[0]]
        require(reported['id'] == identity and reported['members'] == ids, 'source-linked natural membership')
        require(reported['key'] == [list(f['key'][0]), list(f['key'][1]), f['key'][2]] and reported['anchor'] == list(f['anchor']), 'flow key and chronological sender')
        require((reported['first_us'], reported['last_us'], reported['observed'], reported['stored'], reported['visible']) == (rows[ids[0]][0], rows[ids[-1]][0], len(ids), min(len(ids), 100), n), 'flow counts and endpoints')
        require(reported['expiry'] == expiry.get(ids[0]), 'strict global idle expiry')
        require((reported['visible_members'], reported['stored_only'], reported['overflow']) == (ids[:20], ids[20:100], ids[100:]), 'complete suffix accounting')
        physical, applicability = [], []
        prev = rows[ids[0]][0]
        for i in ids[:100]:
            t, d = rows[i]
            physical.append([float(d['pl']), float(Decimal(t-prev)/1000), float((d['src'], d['sport']) != f['anchor']), float(d['win']), float(d['flg']), float(d['ttl'])])
            applicability.append([True, True, True, d['proto'] == 6, d['proto'] == 6, d['proto'] != 146 and ':' not in d['src']])
            prev = t
        require(len(reported['physical']) == len(physical) and all(len(row) == 6 for row in reported['physical']), 'physical row geometry')
        require([bits(x) for row in reported['physical'] for x in row] == [bits(x) for row in physical for x in row] == reported['first100_bits'], 'authoritative first100 float64 bits including signed zero')
        require(reported['first20_bits'] == [bits(x) for row in physical[:20]+[PAD]*(20-n) for x in row], 'first20 padding bits')
        require(all(type(v) is bool for v in reported['occupied']) and reported['occupied'] == [True]*n+[False]*(20-n), 'authoritative occupancy')
        require(reported['applicability'] == applicability and reported['window_applicability'] == applicability[:20]+[[False]*6]*(20-n), 'sentinel applicability')
        require(all(type(v) is bool for key in ('applicability', 'window_applicability') for row in reported[key] for v in row), 'Boolean applicability')
        require(all(ledger['entries'][i]['flow'] == identity for i in ids), 'entry-flow correspondence')
    return dict(occurrences=len(rows), flows=len(flows), issues=len(issues), protocol_counts=dict(protocols),
                repeated_frame_groups=sum(v > 1 for v in duplicate.values()),
                repeated_frame_extra_occurrences=sum(v-1 for v in duplicate.values()),
                overflow_occurrences=sum(len(f['members'][100:]) for f in flows),
                overflow_refresh_witnesses=refresh,
                clock_qualifiers=sum('CLOCK_QUANTIZATION_DISAGREEMENT' in e['qualifiers'] for e in ledger['entries']),
                truncated_records=sum('CAPTURE_TRUNCATION' in e['qualifiers'] for e in ledger['entries']))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', type=Path)
    p.add_argument('--fixtures', type=Path)
    p.add_argument('--pins', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = dict(reviewer='P5-B3 separately implemented stdlib byte/flow audit', imports='stdlib only', status='PASS')
    if a.pilot:
        selected = json.loads(a.pins.read_text())['captures']
        summaries = []
        for spec in selected:
            path = a.pilot/(spec['original_filename']+'.json')
            data = json.loads(path.read_text())
            require(data['status'] == 'BOUNDED_NOOP_PARITY_PASS', 'pilot did not pass')
            require(data['gates'] == GATES, 'non-authorizing gates')
            source, noop = data['source'], data['noop']
            require(source['capture']['artifact'] == noop['capture']['artifact'] == spec['capture_sha256'], 'pinned source/noop hash')
            require(source['capture']['role'] == 'source' and noop['capture']['role'] == 'candidate' and source['capture']['namespace'] != noop['capture']['namespace'], 'separate no-op namespace')
            s, c = audit_ledger(source), audit_ledger(noop)
            require(s == c and (s['occurrences'], s['flows']) == (spec['frame_count'], spec['flow_count']), 'historical counts and complete noop parity')
            require(data['all_noop_occurrences'] == [dict(source=x['identity'], candidate=y['identity']) for x,y in zip(source['entries'], noop['entries'])], 'all occurrence correspondence including duplicates')
            require(data['flow_correspondence'] == [dict(source=x['id'], noop=y['id'], members=x['members']) for x,y in zip(source['flows'],noop['flows'])], 'every natural noop descendant')
            require(data['qualifiers'] == [e['identity'] for e in source['entries'] if e['qualifiers'] or e['issue']], 'complete qualifier evidence')
            summaries.append(dict(capture=spec['original_filename'], evidence_sha256=sha(path.read_bytes()), **s))
        result['captures'] = summaries
        result['scope'] = 'independent complete source/noop observation audit; no candidate or role certification'
    if a.fixtures:
        data = json.loads(a.fixtures.read_text())
        require(data['gates'] == GATES, 'fixture gates')
        counts = Counter()
        def walk(value):
            if isinstance(value, dict):
                if {'capture','entries','flows','order','features','issues'} <= set(value):
                    checked = audit_ledger(value)
                    counts['ledger_observations'] += 1
                    for key in ('occurrences','flows','overflow_refresh_witnesses'):
                        counts[key] += checked[key]
                    return
                for v in value.values():
                    walk(v)
            elif isinstance(value, list):
                for v in value:
                    walk(v)
        require(len({c['id'] for c in data['cases']}) == 66, '66 distinct cases')
        failures = []
        for case in data['cases']:
            require(case['observed'] == case['expected'][0], 'fixture expected outcome')
            if case['observed'] == 'HOLD':
                require(case['reason'] == case['expected'][1] and case['result'] is None, 'negative reason')
            else:
                try:
                    walk(case['result'])
                except ValueError as e:
                    failures.append(dict(case=case['id'], reason=str(e)))
        result['fixture_counts'] = dict(counts)
        result['fixture_evidence_inconsistencies'] = failures
        if failures:
            result['status'] = 'HOLD_FIXTURE_EVIDENCE_INCONSISTENCY'
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(json.dumps(result))
    return int(result['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
