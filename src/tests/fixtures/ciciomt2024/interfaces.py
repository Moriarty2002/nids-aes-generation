"""Evidence-building façade. No file paths accepted implicitly; no native generator calls.
Caller supplies independently observed byte/object snapshots and pinned roots/relations.
A target-only native result is never silently composed into a complete capture.
"""
from .capture import *
from .binding import *
from .native_formats import physical_method,mapping_evidence

def observe_capture(artifact,namespace,role):
    if type(artifact) is bytes:return parse(artifact,namespace,role)
    return from_native_object(artifact,namespace,role)

def slice_proof(full,observed,slots):
    require(full.header==observed.header and len(slots)==len(observed.records) and len(set(slots))==len(slots),'NATIVE_SLICE_HEADER_OR_CARDINALITY')
    for j,i in enumerate(slots):
        require(0<=i<len(full.records),'NATIVE_SLICE_RANGE');a,b=full.records[i],observed.records[j]
        require(a.immutable()==b.immutable() and a.ticks==b.ticks,'NATIVE_SLICE_RECORD_MISMATCH')
    return dict(full=full.artifact,native=observed.artifact,slots=[dict(full=full.identity(i),native=observed.identity(j)) for j,i in enumerate(slots)],native_inventory=reconstruct(observed))

def qualify_capture_pair(source,whole_candidate,*,source_namespace,attempt_namespace,root,root_pin,relation,relation_pin,method,endpoint,native_source=None,native_candidate=None):
    # No authority can be inferred from this result; caller must have independently pinned all artifact bytes.
    s=observe_capture(source,source_namespace,'source');sl=reconstruct(s)
    if whole_candidate is None:
        r=refusal(s,sl,'FULL_CANDIDATE_CONTEXT_MISSING')
        if native_candidate is not None:
            n=observe_capture(native_candidate,attempt_namespace+'/native','candidate');r['observed_native_only']=reconstruct(n)
        return r
    c=None;cl=None;r=None
    try:
        c=observe_capture(whole_candidate,attempt_namespace,'candidate');cl=reconstruct(c)
        r=bind(s,c,sl,cl,root,root_pin,relation,relation_pin)
        require(native_source is not None and native_candidate is not None,'NATIVE_SLICE_OBSERVATION_MISSING')
        ns=observe_capture(native_source,source_namespace+'/native','source');nc=observe_capture(native_candidate,attempt_namespace+'/native','candidate')
        F=root['F']; links={d['source'][-1]:d['candidate'][-1] for d in r['dispositions'] if d['source'] is not None};new=[d['candidate'][-1] for d in r['dispositions'] if d['kind']=='NEW'];candidate_slots=[links[i] for i in F]+new
        r['native_slice_proof']=[slice_proof(s,ns,F),slice_proof(c,nc,candidate_slots)]
        r['method_evidence']=physical_method(method,s,c,{k:v for k,v in r.items() if k!='native_slice_proof'},endpoint)
        r['qualification']='BOUNDED_FIXTURE_FORMAT_PASS' if r['qualification']!='HOLD' else 'HOLD'
        return r
    except Hold as e:
        if r is not None:r['qualification']='HOLD';r['reasons'].append(str(e));return r
        failed=refusal(s,sl,str(e));failed['candidate']=cl
        failed['candidate_artifact_sha256']=c.artifact if c is not None else digest(whole_candidate) if type(whole_candidate) is bytes else None
        return failed
