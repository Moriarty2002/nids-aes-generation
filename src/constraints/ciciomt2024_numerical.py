"""Owner-selected NP01–NP06, bounded CICIoMT2024 numerical qualification v2.

Frozen physical measurements/forward encoding are preserved. Unlike the legacy
scalar gate, representation, benchmark eligibility and independently evidenced
method feasibility are separate. Trusted ledger/receipt bytes enter separately
from proposals; the bounded fixture caller must establish their provenance.
This API authenticates no producer and never grants real admission.
P5-B7 preserves the accepted chronological natural-descendant selection. Unlike
the B6 omission, bounded feasibility is bound to that exact assessed descendant
and its complete occurrence membership, not merely the whole candidate ledger.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from core.dual_representation import encode_normalized32
from core.packet_schema import CICIOMT2024_FIELDS as FIELDS, CICIOMT2024_PAD_VALUES

VERSION = 'ciciomt2024_np01_np06_bounded_v2'
PAD = np.array([CICIOMT2024_PAD_VALUES[n] for n in FIELDS], dtype=np.float64)


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _reason(code: str, position: int | None = None, field: str | None = None) -> dict:
    return dict(code=code, position=position, field=field)


def field_decisions(physical: np.ndarray, protocols: Sequence[int] | None) -> dict:
    """Classify field domains only; PASS does not establish source provenance."""
    reasons = []
    if not isinstance(physical, np.ndarray) or physical.dtype != np.float64 or physical.ndim != 2 or physical.shape[1] != 6:
        return dict(representation='INVALID', benchmark='NOT_ASSESSED', reasons=[_reason('PHYSICAL64_LAYOUT')])
    if not np.isfinite(physical).all():
        return dict(representation='INVALID', benchmark='NOT_ASSESSED', reasons=[_reason('NONFINITE_PHYSICAL')])
    for i, row in enumerate(physical):
        for j, name in enumerate(FIELDS):
            v = row[j]
            invalid = ((name == 'PL' and (v < 0 or v != np.rint(v))) or
                       (name == 'IAT' and v < 0) or
                       (name == 'DIR' and v not in (0, 1)) or
                       (name == 'TTL' and (v < 0 or v > 255 or v != np.rint(v))))
            if invalid:
                reasons.append(_reason('INVALID_' + name, i, name))
    if protocols is None:
        return dict(representation='INVALID' if reasons else 'HOLD', benchmark='NOT_ASSESSED',
                    reasons=reasons + [_reason('MISSING_PROTOCOL_APPLICABILITY')])
    if len(protocols) != len(physical) or any(type(p) is not int or p not in (0, 1, 2, 6, 17, 58, 146) for p in protocols):
        return dict(representation='HOLD', benchmark='NOT_ASSESSED', reasons=reasons + [_reason('UNSUPPORTED_PROTOCOL_EVIDENCE')])
    for i, (row, proto) in enumerate(zip(physical, protocols)):
        for j, upper in ((3, 65535), (4, 511)):
            v = row[j]
            valid = (0 <= v <= upper and v == np.rint(v)) if proto == 6 else v == -1
            if not valid:
                reasons.append(_reason('INVALID_TCP_' + FIELDS[j] if proto == 6 else 'INVALID_NON_TCP_' + FIELDS[j], i, FIELDS[j]))
    if reasons:
        return dict(representation='INVALID', benchmark='NOT_ASSESSED', reasons=reasons)
    profile = []
    for i, (row, proto) in enumerate(zip(physical, protocols)):
        if row[0] > 1500:
            profile.append(_reason('BENCHMARK_PL_OUT_OF_PROFILE', i, 'PL'))
        if proto == 6 and row[4] > 255:
            profile.append(_reason('BENCHMARK_FLG_OUT_OF_PROFILE', i, 'FLG'))
    return dict(representation='PASS', benchmark='OUT_OF_PROFILE' if profile else 'PASS', reasons=profile)


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(np.ascontiguousarray(a).view(np.uint64), np.ascontiguousarray(b).view(np.uint64))


def _slice_context(receipt: Mapping, links: dict, new: set) -> bool:
    proofs = receipt.get('native_slice_proof', [])
    if len(proofs) != 2:
        return False
    expected_slots = (set(receipt['scope']['F']), {links[i] for i in receipt['scope']['F']} | new)
    for proof, full, slots in zip(proofs, (receipt['source'], receipt['candidate']), expected_slots):
        native = proof['native_inventory']
        if proof['full'] != full['capture']['artifact'] or proof['native'] != native['capture']['artifact']:
            return False
        if len(proof['slots']) != len(native['entries']) or len(proof['slots']) != len(slots):
            return False
        if {p['full'][-1] for p in proof['slots']} != slots or {p['native'][-1] for p in proof['slots']} != set(range(len(native['entries']))):
            return False
        for pair in proof['slots']:
            a, b = full['entries'][pair['full'][-1]], native['entries'][pair['native'][-1]]
            if pair['full'] != a['identity'] or pair['native'] != b['identity']:
                return False
            if any(a['raw'][key] != b['raw'][key] for key in ('seconds', 'fraction', 'resolution', 'ticks', 'frame', 'caplen', 'origlen')):
                return False
    return True


def _selected_flow(receipt: Mapping, assessed: Mapping, links: dict, new: set, reasons: list) -> str | None:
    """Reconstruct B4's chronological selection; no favorable descendant fallback."""
    def refuse(code, status):
        reasons.append(_reason(code))
        return status

    if any(receipt.get(key) is None for key in ('selected', 'descendants', 'nonselected')):
        return refuse('MISSING_SELECTED_FLOW_EVIDENCE', 'HOLD')
    source, candidate, scope = receipt['source'], receipt['candidate'], receipt['scope']
    selected = receipt['selected']
    meta = candidate['capture']
    if (type(selected) is not list or len(selected) != 4 or
            any(type(v) is not str for v in selected[:3]) or type(selected[3]) is not int or
            selected[:3] != [meta['namespace'], meta['role'], meta['artifact']] or selected[3] < 0):
        return refuse('INVALID_SELECTED_FLOW_ID', 'INVALID')
    selected_matches = [f for f in candidate['flows'] if canonical(f['id']) == canonical(selected)]
    if len(selected_matches) != 1:
        return refuse('INVALID_SELECTED_FLOW_ID', 'INVALID')
    try:
        target_flow = next(f for f in source['flows'] if f['id'] == scope['flow_id'])
        if canonical(target_flow['members']) != canonical(scope['F']):
            raise ValueError('incomplete or reordered source target')
        target = {links[i] for i in scope['T']}
        descendants = []
        all_members = []
        for flow in candidate['flows']:
            members = flow['members']
            if (type(members) is not list or not members or
                    any(type(i) is not int or not 0 <= i < len(candidate['entries']) for i in members)):
                raise ValueError('invalid natural membership')
            member_set = set(members)
            if (len(member_set) != len(members) or
                    members != [i for i in candidate['order'] if i in member_set] or
                    any(canonical(candidate['entries'][i]['flow']) != canonical(flow['id']) for i in members)):
                raise ValueError('contradictory natural membership')
            all_members.extend(members)
            if member_set & target:
                if flow['key'] != target_flow['key'] or flow['first_us'] != candidate['entries'][members[0]]['raw']['canonical_us']:
                    raise ValueError('contradictory descendant key or chronology')
                parents = sorted(i for i, j in links.items() if j in member_set)
                descendants.append(dict(id=flow['id'], members=members, parents=parents,
                    first_us=flow['first_us'], target_parents=[i for i in parents if i in scope['T']],
                    new=sorted(new & member_set), context_overlap=[i for i in parents if i in scope['K']]))
        if len(all_members) != len(set(all_members)):
            raise ValueError('duplicate natural membership')
        descendants.sort(key=lambda f: (f['first_us'], f['members'][0]))
        descendant_members = {i for f in descendants for i in f['members']}
        if not descendants or not (target | new) <= descendant_members:
            raise ValueError('incomplete descendant accounting')
        nonselected = [dict(id=f['id'], reason='LATER_DESCENDANT_NO_FALLBACK') for f in descendants[1:]]
        if (canonical(receipt['descendants']) != canonical(descendants) or
                canonical(selected) != canonical(descendants[0]['id']) or
                canonical(receipt['nonselected']) != canonical(nonselected)):
            raise ValueError('contradictory selection receipt')
    except (KeyError, IndexError, TypeError, ValueError, StopIteration):
        return refuse('CONTRADICTORY_DESCENDANT_MEMBERSHIP', 'INVALID')
    if canonical(assessed['id']) != canonical(selected):
        later = any(canonical(assessed['id']) == canonical(f['id']) for f in descendants[1:])
        return refuse('NONSELECTED_DESCENDANT' if later else 'UNRELATED_SELECTED_FLOW', 'HOLD')
    if (len(descendants) != 1 or any(f['context_overlap'] for f in descendants) or
            receipt['qualification'] != 'BOUNDED_FIXTURE_FORMAT_PASS' or receipt['reasons']):
        return refuse('UNQUALIFIED_FLOW_SELECTION', 'HOLD')
    return None


def _delegation(receipt: Mapping | None, independent: bytes | None, ledger: Mapping, assessed: Mapping, reasons: list) -> str:
    if receipt is None or independent is None:
        reasons.append(_reason('MISSING_DELEGATED_EVIDENCE'))
        return 'HOLD'
    try:
        matching = canonical(receipt) == independent
    except (TypeError, ValueError):
        matching = False
    if not matching:
        reasons.append(_reason('CONTRADICTORY_DELEGATED_EVIDENCE'))
        return 'HOLD'
    if receipt.get('qualification') == 'BOUNDED_MAPPING_SCHEMA_PASS':
        reasons.append(_reason('METHOD_MAPPING_ONLY'))
        return 'HOLD'
    try:
        source, candidate, scope = receipt['source'], receipt['candidate'], receipt['scope']
        if scope['method'] not in ('DeepRed', 'Mirage'):
            reasons.append(_reason('METHOD_FEASIBILITY_NOT_QUALIFIED'))
            return 'HOLD'
        if canonical(candidate) != canonical(ledger):
            raise ValueError('DELEGATION_CANDIDATE_BINDING')
        if receipt['root_pin'] != hashlib.sha256(canonical(scope)).hexdigest() or receipt['relation_pin'] != hashlib.sha256(canonical(receipt['relation'])).hexdigest():
            raise ValueError('DELEGATION_SCOPE_BINDING')
        if scope['domain'] != 'OFFLINE_CONTROLLED_FLOW_NON_AUTHORIZING':
            raise ValueError('DELEGATION_AUTHORITY_SCOPE')
        if scope['source'] != source['capture']['artifact'] or receipt['relation']['candidate'] != candidate['capture']['artifact']:
            raise ValueError('DELEGATION_OCCURRENCE_BINDING')
        pairs = receipt['relation']['pairs']
        if any(type(p) is not list or len(p) != 2 or any(type(v) is not int for v in p) for p in pairs):
            raise ValueError('DELEGATION_OCCURRENCE_LINKAGE')
        links = dict(pairs)
        if len(links) != len(pairs) or len(set(links.values())) != len(links) or set(links) != set(range(len(source['entries']))) or any(j < 0 or j >= len(candidate['entries']) for j in links.values()):
            raise ValueError('DELEGATION_OCCURRENCE_LINKAGE')
        U, F, E, V, K = (set(scope[k]) for k in ('U', 'F', 'E', 'Vp', 'K'))
        if U != set(links) or not E <= F <= U or V != F-E or K != U-F or set(scope['T']) != F:
            raise ValueError('DELEGATION_PROTECTION_PARTITION')
        target = next(flow for flow in source['flows'] if flow['id'] == scope['flow_id'])
        if set(target['members']) != F:
            raise ValueError('DELEGATION_INCOMPLETE_TARGET')
        new = set(range(len(candidate['entries']))) - set(links.values())
        if new and not (scope['insert'] and scope['method'] == 'DeepRed'):
            raise ValueError('INSERTION_NOT_SCOPED')
        if source['capture']['header'] != candidate['capture']['header']:
            raise ValueError('PROTECTED_CAPTURE_METADATA')
        for i, j in links.items():
            a, b = source['entries'][i], candidate['entries'][j]
            if a['decoded'] is not None and b['decoded'] is not None:
                if any(a['decoded'][k] != b['decoded'][k] for k in ('src', 'dst', 'sport', 'dport', 'proto', 'flg')):
                    raise ValueError('IMMUTABLE_DIR_FLG_OR_ENDPOINT')
                af = next(f for f in source['flows'] if f['id'] == a['flow'])
                bf = next(f for f in candidate['flows'] if f['id'] == b['flow'])
                if af['anchor'] != bf['anchor']:
                    raise ValueError('IMMUTABLE_DIR_FLG_OR_ENDPOINT')
            elif canonical(a['decoded']) != canonical(b['decoded']):
                raise ValueError('DELEGATION_DECODE_CHANGE')
            if i in V | K:
                if any(a['raw'][k] != b['raw'][k] for k in ('frame', 'caplen', 'origlen')):
                    raise ValueError('PROTECTED_BYTES_CHANGED')
            if i in K or (i in V and not scope['protected_retime']):
                if any(a['raw'][k] != b['raw'][k] for k in ('seconds', 'fraction', 'resolution', 'ticks')):
                    raise ValueError('PROTECTED_TIMESTAMP_CHANGED')
        for protected in (V, K):
            before = [links[i] for i in source['order'] if i in protected]
            after = [j for j in candidate['order'] if j in set(before)]
            if before != after:
                raise ValueError('PROTECTED_CANONICAL_ORDER')
        selection = _selected_flow(receipt, assessed, links, new, reasons)
        if selection is not None:
            return selection
        if receipt['method_evidence']['qualification'] != 'BOUNDED_FORMAT_PASS' or receipt['method_evidence']['method'] != scope['method']:
            reasons.append(_reason('METHOD_FEASIBILITY_NOT_QUALIFIED'))
            return 'HOLD'
        if not _slice_context(receipt, links, new) or receipt['reasons']:
            reasons.append(_reason('MISSING_COMPLETE_METHOD_CONTEXT'))
            return 'HOLD'
        return 'PASS_BOUNDED_FIXTURE'
    except (KeyError, IndexError, TypeError, ValueError, StopIteration) as exc:
        code = str(exc) if isinstance(exc, ValueError) else 'MALFORMED_DELEGATED_EVIDENCE'
        reasons.append(_reason(code))
        return 'INVALID'


def qualify_numerical_contract(
    physical: np.ndarray, normalized: np.ndarray, occupied: np.ndarray, *,
    statistics_bytes: bytes, statistics_pin: str, evidence: Mapping | None = None, independent_evidence: bytes | None = None,
    applicability: np.ndarray | None = None, flow_index: int = 0,
    delegation: Mapping | None = None, independent_delegation: bytes | None = None,
) -> dict:
    """Qualify one first20 window against separately established full evidence.

    ``independent_evidence`` and ``independent_delegation`` are canonical JSON
    bytes from the independent fixture authority, not candidate-provided pins.
    Callers must establish that boundary externally. No production authority is
    certified by this function, including when every bounded decision passes.
    """
    reasons, invalid, hold = [], False, False
    encoding_verified = False
    def invalid_reason(code, position=None, field=None):
        nonlocal invalid
        invalid = True; reasons.append(_reason(code, position, field))
    def held(code):
        nonlocal hold
        hold = True; reasons.append(_reason(code))
    shape_ok = isinstance(physical, np.ndarray) and physical.dtype == np.float64 and physical.shape == (20, 6)
    if not shape_ok or not np.isfinite(physical).all():
        invalid_reason('PHYSICAL64_LAYOUT' if not shape_ok else 'NONFINITE_PHYSICAL')
    mask_ok = isinstance(occupied, np.ndarray) and occupied.dtype == np.bool_ and occupied.shape == (20,)
    if not mask_ok:
        invalid_reason('BOOLEAN_OCCUPANCY_REQUIRED')
    elif not occupied.any() or not np.array_equal(occupied, np.arange(20) < int(occupied.sum())):
        invalid_reason('NONPREFIX_OCCUPANCY')
    if shape_ok and mask_ok and np.any(physical[~occupied].view(np.uint64) != PAD.view(np.uint64)):
        invalid_reason('NONCANONICAL_PADDING')
    statistics = None
    if type(statistics_bytes) is not bytes or hashlib.sha256(statistics_bytes).hexdigest() != statistics_pin:
        held('STATISTICS_IDENTITY_MISMATCH')
    else:
        statistics = json.loads(statistics_bytes)
        statistics = {name: np.asarray(statistics[name], dtype=np.float32) for name in ('mean', 'std')}
    if not isinstance(normalized, np.ndarray) or normalized.dtype != np.float32 or normalized.shape != (20, 6) or not np.isfinite(normalized).all():
        invalid_reason('NORMALIZED32_LAYOUT')
    elif shape_ok and statistics and np.isfinite(physical).all():
        expected = encode_normalized32(physical[None], FIELDS, statistics['mean'], statistics['std'])[0]
        encoding_verified = np.array_equal(expected.view(np.uint32), np.ascontiguousarray(normalized).view(np.uint32))
        if not encoding_verified:
            invalid_reason('ENCODING_MISMATCH')
    protocols = None
    matched = False
    if evidence is None or independent_evidence is None:
        held('MISSING_INDEPENDENT_EVIDENCE')
    else:
        try:
            matched = canonical(evidence) == independent_evidence
        except (TypeError, ValueError):
            matched = False
        if not matched:
            held('CONTRADICTORY_INDEPENDENT_EVIDENCE')
    if matched:
        try:
            if type(flow_index) is not int or not 0 <= flow_index < len(evidence['flows']):
                raise ValueError('flow index outside independently evidenced domain')
            flow = evidence['flows'][flow_index]
            members = flow['members']; entries = evidence['entries']
            protocols = [entries[i]['decoded']['proto'] for i in flow['visible_members']]
            if evidence['features'] != list(FIELDS) or flow['stored'] != min(len(members), 100) or flow['visible'] != min(len(members), 20) or flow['visible_members'] != members[:20] or flow['stored_only'] != members[20:100] or flow['overflow'] != members[100:] or flow['observed'] != len(members):
                held('INCOMPLETE_FLOW_ACCOUNTING')
            if mask_ok and occupied.tolist() != flow['occupied']:
                invalid_reason('OCCUPANCY_EVIDENCE_MISMATCH')
            if not isinstance(applicability, np.ndarray) or applicability.dtype != np.bool_ or applicability.shape != (20, 6):
                held('MISSING_PROTOCOL_APPLICABILITY')
            elif applicability.tolist() != flow['window_applicability']:
                held('CONTRADICTORY_PROTOCOL_APPLICABILITY')
            for position, i in enumerate(flow['visible_members']):
                proto = entries[i]['decoded']['proto']
                actual_ap = flow['window_applicability'][position]
                if actual_ap[3:5] != [proto == 6, proto == 6]:
                    held('CONTRADICTORY_PROTOCOL_APPLICABILITY')
            if any(any(row) for row in flow['window_applicability'][flow['visible']:]):
                invalid_reason('PADDED_APPLICABILITY')
            if shape_ok:
                authority = np.array(flow['physical'][:20] + [PAD.tolist() for _ in range(20-flow['visible'])], dtype=np.float64)
                if not _same_bits(physical, authority):
                    invalid_reason('PHYSICAL_EVIDENCE_MISMATCH')
                if physical[0, 1].view(np.uint64) != np.float64(0).view(np.uint64):
                    invalid_reason('INITIAL_IAT_NOT_POSITIVE_ZERO', 0, 'IAT')
                for position, i in enumerate(members[:20]):
                    expected_iat = 0.0 if position == 0 else (entries[i]['raw']['canonical_us']-entries[members[position-1]]['raw']['canonical_us'])/1000.0
                    if physical[position, 1].view(np.uint64) != np.float64(expected_iat).view(np.uint64):
                        invalid_reason('IAT_TIMESTAMP_MISMATCH', position, 'IAT')
            if evidence['order'] != sorted(range(len(entries)), key=lambda i: (entries[i]['raw']['canonical_us'], i)):
                held('CANONICAL_ORDER_CONTRADICTION')
            if evidence['issues'] or any(entry['qualifiers'] for entry in entries):
                held('CAPTURE_OR_CLOCK_QUALIFIER')
        except (KeyError, IndexError, TypeError, ValueError):
            held('MALFORMED_INDEPENDENT_EVIDENCE')
    fields = field_decisions(physical[occupied] if shape_ok and mask_ok else np.empty((0,0)), protocols)
    reasons.extend(fields['reasons'])
    representation = 'INVALID' if invalid or fields['representation'] == 'INVALID' else 'HOLD' if hold or fields['representation'] == 'HOLD' else 'PASS'
    benchmark = fields['benchmark'] if representation == 'PASS' else 'NOT_ASSESSED'
    if representation == 'PASS':
        method = _delegation(delegation, independent_delegation, evidence, flow, reasons)
    else:
        method = 'NOT_ASSESSED'
    if benchmark == 'OUT_OF_PROFILE' and method == 'PASS_BOUNDED_FIXTURE':
        reasons.append(_reason('BENCHMARK_PREVENTS_METHOD_QUALIFICATION'))
        method = 'HOLD'
    return dict(version=VERSION, decisions=dict(representation=representation, benchmark=benchmark, method_feasibility=method),
                reasons=reasons, encoding_verified=bool(encoding_verified),
                real_admission='REAL_ADMISSION_HOLD', production_authentication='NOT_CERTIFIED',
                formal_external_acceptance='PENDING_INDEPENDENT_REVIEW')
