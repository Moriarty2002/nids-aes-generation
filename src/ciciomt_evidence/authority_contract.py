"""Offline owner-pinned metadata receipt contract, controlled fixture domain v1.

Original local mechanisms pin experiment bytes or HMAC-seal private run records.
This separate contract additionally requires externally supplied registration,
distinct enrolled producer/verifier roles and exact receipt/context commitments.
Its mandatory difference is a non-traffic fixture-only domain: no actual actor,
production authentication, execution/admission route or file access is provided.
"""
import hashlib
import json
import re

VERSION = 'ciciomt2024_b8_controlled_authority_v1'
DOMAIN = 'CONTROLLED_NON_TRAFFIC_EVIDENCE'
MAX_BYTES = 32768
SHA = re.compile(r'[0-9a-f]{64}\Z')
IDENTITY_FIELDS = {'root_id', 'assignment_id', 'attempt_id', 'scope'}
DIGEST_FIELDS = {v + '_sha256' for v in ('source', 'artifact', 'code', 'configuration',
    'normalization', 'schema', 'split', 'provenance', 'occurrence_relation', 'protection_policy')}


class Refusal(Exception):
    def __init__(self, code, status='INVALID'):
        self.code, self.status = code, status


def need(ok, code, status='INVALID'):
    if not ok:
        raise Refusal(code, status)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def is_sha(value):
    return type(value) is str and bool(SHA.fullmatch(value))


def fixture_id(value):
    return type(value) is str and 8 < len(value) <= 128 and value.startswith('fixture:') and value.isascii() and all(c.isprintable() and not c.isspace() for c in value)


def parse(raw):
    need(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES, 'METADATA_SIZE_OR_TYPE')
    def pairs(items):
        value = {}
        for key, item in items:
            need(key not in value, 'DUPLICATE_JSON_KEY')
            value[key] = item
        return value
    def nonfinite(_):
        raise Refusal('MALFORMED_JSON')
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=nonfinite)
    except (ValueError, UnicodeError, RecursionError):
        raise Refusal('MALFORMED_JSON') from None


def context_ok(context):
    return (type(context) is dict and set(context) == IDENTITY_FIELDS | DIGEST_FIELDS | {'root_epoch'} and
            all(fixture_id(context[k]) for k in IDENTITY_FIELDS) and
            type(context['root_epoch']) is int and 1 <= context['root_epoch'] <= 2**31-1 and
            all(is_sha(context[k]) for k in DIGEST_FIELDS))


def registration(raw, pin, expected):
    need(is_sha(pin), 'MALFORMED_OWNER_ROOT_PIN')
    root = parse(raw)
    need(digest(raw) == pin, 'OWNER_ROOT_BINDING_MISMATCH')
    need(type(root) is dict and set(root) == {'schema','domain','context','actors','revoked_actor_ids','receipt_sha256'} and
         root['schema'] == 'b8_registration_v1', 'REGISTRATION_SCHEMA')
    need(root['domain'] == DOMAIN, 'NONCONTROLLED_DOMAIN', 'HOLD')
    need(context_ok(expected), 'EXPECTED_CONTEXT_SCHEMA')
    need(context_ok(root['context']) and canonical(root['context']) == canonical(expected), 'REGISTRATION_CONTEXT_MISMATCH')
    actors = root['actors']
    need(type(actors) is list and 2 <= len(actors) <= 16, 'ACTOR_REGISTRATION_SCHEMA')
    identities = set()
    for actor in actors:
        need(type(actor) is dict and set(actor) == {'actor_id','role','scopes'}, 'ACTOR_REGISTRATION_SCHEMA')
        need(fixture_id(actor['actor_id']), 'NONCONTROLLED_IDENTITY', 'HOLD')
        need(actor['actor_id'] not in identities and actor['role'] in ('producer','verifier') and
             type(actor['scopes']) is list and 1 <= len(actor['scopes']) <= 16 and
             all(fixture_id(s) for s in actor['scopes']) and len(set(actor['scopes'])) == len(actor['scopes']), 'ACTOR_REGISTRATION_SCHEMA')
        identities.add(actor['actor_id'])
    revoked = root['revoked_actor_ids']; pins = root['receipt_sha256']
    need(type(revoked) is list and len(revoked) <= 16 and all(fixture_id(i) for i in revoked) and len(set(revoked)) == len(revoked), 'REGISTRATION_SCHEMA')
    need(type(pins) is dict and set(pins) == {'producer','verifier'} and all(is_sha(v) for v in pins.values()), 'REGISTRATION_SCHEMA')
    return root


def receipts(bundle, root, expected, pin):
    need(type(bundle) is dict, 'BUNDLE_SCHEMA')
    need(not {'approved_registration','authority_verified','root','owner_pin'} & set(bundle), 'CANDIDATE_SELF_AUTHORIZATION')
    for role in ('producer','verifier'):
        need(role + '_receipt' in bundle and bundle[role + '_receipt'] is not None, 'MISSING_' + role.upper() + '_RECEIPT', 'HOLD')
    need(set(bundle) == {'schema','domain','registration_sha256','producer_receipt','verifier_receipt'} and bundle['schema'] == 'b8_bundle_v1', 'BUNDLE_SCHEMA')
    need(bundle['domain'] == DOMAIN, 'NONCONTROLLED_DOMAIN', 'HOLD')
    need(bundle['registration_sha256'] == pin, 'ENVELOPE_ROOT_BINDING_MISMATCH')
    producer, verifier = bundle['producer_receipt'], bundle['verifier_receipt']
    for role, receipt in (('producer', producer), ('verifier', verifier)):
        fields = {'schema','domain','role','actor_id','context'} | ({'producer_receipt_sha256','verdict'} if role == 'verifier' else set())
        need(type(receipt) is dict and set(receipt) == fields and receipt['schema'] == 'b8_receipt_v1' and
             receipt['role'] == role, 'RECEIPT_SCHEMA')
        need(receipt['domain'] == DOMAIN, 'NONCONTROLLED_DOMAIN', 'HOLD')
        need(fixture_id(receipt['actor_id']), 'NONCONTROLLED_IDENTITY', 'HOLD')
        need(context_ok(receipt['context']) and canonical(receipt['context']) == canonical(expected), 'RECEIPT_CONTEXT_MISMATCH')
        if role == 'verifier':
            need(receipt['verdict'] == 'VERIFIED_METADATA_ONLY' and is_sha(receipt['producer_receipt_sha256']), 'RECEIPT_SCHEMA')
    need(producer['actor_id'] != verifier['actor_id'], 'VERIFIER_NOT_INDEPENDENT')
    for role, receipt in (('producer', producer), ('verifier', verifier)):
        enrolled = next((a for a in root['actors'] if a['actor_id'] == receipt['actor_id'] and a['role'] == role), None)
        need(enrolled is not None, 'UNREGISTERED_' + role.upper(), 'HOLD')
        need(expected['scope'] in enrolled['scopes'], 'ACTOR_SCOPE_MISMATCH')
        need(receipt['actor_id'] not in root['revoked_actor_ids'], 'AUTHORITY_REVOKED')
    need(verifier['producer_receipt_sha256'] == digest(canonical(producer)), 'VERIFIER_PRODUCER_BINDING_MISMATCH')
    need(all(root['receipt_sha256'][role] == digest(canonical(bundle[role + '_receipt'])) for role in ('producer','verifier')), 'REGISTERED_RECEIPT_MISMATCH')


def assess_evidence_authority(bundle_bytes, *, approved_registration_bytes,
        approved_registration_sha256, expected_context, consumed_attempt_ids):
    """Assess controlled metadata against a separately acquired registration.

    Trusted keyword inputs must come from the independent owner/reviewer
    boundary. Candidate declarations cannot establish it. There is no live
    mode: positive checks remain controlled and all actual authority gates HOLD.
    """
    token = None
    try:
        for value, reason in ((approved_registration_bytes,'MISSING_OWNER_REGISTRATION'),
                (approved_registration_sha256,'MISSING_OWNER_ROOT_PIN'),
                (expected_context,'MISSING_EXPECTED_CONTEXT'), (consumed_attempt_ids,'MISSING_REPLAY_CONTEXT'),
                (bundle_bytes,'MISSING_EVIDENCE_BUNDLE')):
            need(value is not None, reason, 'HOLD')
        root = registration(approved_registration_bytes, approved_registration_sha256, expected_context)
        receipts(parse(bundle_bytes), root, expected_context, approved_registration_sha256)
        need(type(consumed_attempt_ids) in (list, tuple) and len(consumed_attempt_ids) <= 1024 and all(is_sha(v) for v in consumed_attempt_ids), 'REPLAY_CONTEXT_SCHEMA')
        token = digest(canonical([expected_context[k] for k in ('root_id','root_epoch','assignment_id','attempt_id')]))
        need(token not in consumed_attempt_ids, 'REPLAYED_ATTEMPT')
        state, reasons = 'PASS_CONTROLLED_BINDINGS', []
    except Refusal as exc:
        state, reasons, token = exc.status, [exc.code], None
    return dict(version=VERSION, decision=state, reasons=reasons, review_token=token,
        production_authentication='NOT_CERTIFIED', real_admission='REAL_ADMISSION_HOLD',
        execution_authorized=False, durable_replay_prevention_certified=False,
        genuine_actor_identity_established=False, downstream_TOCTOU_protection_certified=False)
