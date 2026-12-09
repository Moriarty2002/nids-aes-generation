"""Independent scope and occurrence binding; no production authentication."""
from .capture import *
GATES=dict(real_admission='REAL_ADMISSION_HOLD',cnn_scoring='CNN_SCORING_NOT_AUTHORIZED',native_T30='NOT_RUN',production_authentication='NOT_CERTIFIED',physical_certification='NOT_CERTIFIED',active_numerical='COMPATIBILITY_HOLD',aggregate='DEFERRED_ORCHESTRATOR',label_verified=False,role_verified=False,attack_admitted=False,P6='NOT_IMPLEMENTED',P7='NOT_RUN')
METHODS={'DeepRed','Mirage','TANTRA','DummyPCAPMutator'}

def scope(s,ledger,method,first,editable=(),insert=False,protected_retime=False):
    require(method in METHODS and type(insert) is bool and type(protected_retime) is bool,'METHOD_OR_SCOPE_FLAGS')
    f=next((f for f in ledger['flows'] if f['members'][0]==first),None);require(f is not None,'TARGET_NOT_FULL_FLOW')
    F=f['members']; E=list(editable);require(all(type(i) is int for i in E) and len(set(E))==len(E) and set(E)<=set(F),'EDIT_SCOPE')
    U=list(range(len(s.records))); V=[i for i in F if i not in E];K=[i for i in U if i not in F]
    return dict(domain='OFFLINE_CONTROLLED_FLOW_NON_AUTHORIZING',source=s.artifact,namespace=s.namespace,method=method,U=U,F=F,E=E,Vp=V,K=K,T=F,insert=bool(insert),protected_retime=bool(protected_retime),flow_id=f['id'],label_verified=False,role_verified=False)

def _ordered(ledger,ids):
    return [i for i in ledger['order'] if i in ids]

def bind(s,c,sl,cl,root,root_pin,relation,relation_pin):
    """root/relations are independently supplied fixture evidence, never candidate claims.
    Relation pins ensure exact binding only; provenance remains unverified in production.
    """
    require(sl==reconstruct(s) and cl==reconstruct(c),'INVENTORY_MISMATCH')
    require(s.namespace!=c.namespace,'IDENTITY_NAMESPACE_COLLISION')
    require(pin(root)==root_pin and root==scope(s,sl,root['method'],root['F'][0],root['E'],root['insert'],root['protected_retime']),'ROOT_MISMATCH')
    require(set(relation)=={'source','candidate','source_namespace','candidate_namespace','root','pairs','basis'},'RELATION_SCHEMA')
    require(pin(relation)==relation_pin and relation['source']==s.artifact and relation['candidate']==c.artifact and relation['source_namespace']==s.namespace and relation['candidate_namespace']==c.namespace and relation['root']==root_pin,'RELATION_PIN')
    require(s.role=='source' and c.role=='candidate' and s.header==c.header,'CAPTURE_METADATA_CHANGED')
    require(relation['basis'] in ('EXACT_NOOP_ORDINAL','CONTROLLED_FIXTURE_TRACE'),'UNVERIFIED_LINEAGE')
    pairs=relation['pairs']; require(type(pairs) is list and all(type(x) is list and len(x)==2 and all(type(i) is int for i in x) for x in pairs),'RELATION_SCHEMA')
    links=dict(pairs);require(len(links)==len(pairs) and len(set(links.values()))==len(links),'DUPLICATE_LINEAGE')
    require(set(links)<=set(root['U']) and all(0<=j<len(c.records) for j in links.values()),'LINEAGE_RANGE')
    require(set(links)==set(root['U']),'ORIGINAL_UNACCOUNTED_OR_DELETED') # no native method supports deletion
    new=sorted(set(range(len(c.records)))-set(links.values())); require(not new or root['insert'] and root['method']=='DeepRed','INSERTION_NOT_SCOPED')
    if relation['basis']=='EXACT_NOOP_ORDINAL': require(s.artifact==c.artifact and all(i==j for i,j in pairs) and not new,'NOOP_IDENTITY')
    K=set(root['K']);Vp=set(root['Vp']); E=set(root['E']); dispositions=[]
    for i,j in sorted(links.items()):
        a,b=s.records[i],c.records[j]; same=a.immutable()==b.immutable(); retimed=a.ticks!=b.ticks
        require(i in E or same,'PROTECTED_BYTES_OR_METADATA');require(i not in K or not retimed,'CONTEXT_RETIMED');require(i not in Vp or not retimed or root['protected_retime'],'PROTECTED_RETIME_NOT_SCOPED')
        if sl['entries'][i]['decoded'] and cl['entries'][j]['decoded']:
            x,y=sl['entries'][i]['decoded'],cl['entries'][j]['decoded'];require((x['src'],x['dst'],x['sport'],x['dport'],x['proto'])==(y['src'],y['dst'],y['sport'],y['dport'],y['proto']),'LINKED_ENDPOINT_CHANGED')
        else:require(same and sl['entries'][i]['issue'] is not None and cl['entries'][j]['issue'] is not None,'DECODE_LINEAGE_UNKNOWN')
        dispositions.append(dict(source=s.identity(i),candidate=c.identity(j),kind='RETAINED' if same else 'EDITED',retimed=retimed,raw_ordinal_changed=i!=j))
    for ids in (Vp,K):
        require([links[i] for i in _ordered(sl,ids)]==_ordered(cl,{links[i] for i in ids}),'PROTECTED_CANONICAL_ORDER')
    for j in new:dispositions.append(dict(source=None,candidate=c.identity(j),kind='NEW',retimed=None,raw_ordinal_changed=None))
    edge_map={}
    for i,j in links.items():
        sf=sl['entries'][i]['flow'];cf=cl['entries'][j]['flow']
        if sf is not None and cf is not None:edge_map.setdefault((tuple(sf),tuple(cf)),[]).append(i)
    flow_edges=[dict(source=list(sf),candidate=list(cf),parents=ids) for (sf,cf),ids in sorted(edge_map.items())]
    target={links[i] for i in root['T']}; Fkey=next(f['key'] for f in sl['flows'] if f['id']==root['flow_id']); descendants=[]
    for f in cl['flows']:
        m=set(f['members']); parents=sorted(i for i,j in links.items() if j in m)
        if m&target:
            require(f['key']==Fkey,'TARGET_KEY_CHANGED');descendants.append(dict(id=f['id'],members=f['members'],parents=parents,first_us=f['first_us'],target_parents=[i for i in parents if i in root['T']],new=[j for j in new if j in m],context_overlap=[i for i in parents if i in K]))
    descendants.sort(key=lambda f:(f['first_us'],f['members'][0])); require(descendants,'TARGET_LINEAGE_EMPTY')
    require(all(j in {k for f in descendants for k in f['members']} for j in new),'NEW_OUTSIDE_TARGET_DESCENDANTS')
    reasons=[]
    if len(descendants)!=1:reasons.append('FROZEN_EVALUATOR_SPLIT_HOLD')
    if any(f['context_overlap'] for f in descendants):reasons.append('TARGET_CONTEXT_MERGE_HOLD')
    if sl['issues'] or cl['issues'] or any(e['qualifiers'] for e in sl['entries']+cl['entries']):reasons.append('DECODE_OR_CAPTURE_QUALIFIER_HOLD')
    counts={k:sum(d['kind']==k for d in dispositions) for k in ('RETAINED','EDITED','NEW')};counts.update(DELETED=0,REPLACED=0)
    assert counts['RETAINED']+counts['EDITED']==len(s.records) and counts['RETAINED']+counts['EDITED']+counts['NEW']==len(c.records)
    return dict(scope=root,root_pin=root_pin,relation=relation,relation_pin=relation_pin,source=sl,candidate=cl,dispositions=dispositions,counts=counts,flow_edges=flow_edges,descendants=descendants,selected=descendants[0]['id'],nonselected=[dict(id=f['id'],reason='LATER_DESCENDANT_NO_FALLBACK') for f in descendants[1:]],qualification='HOLD' if reasons else 'BOUNDED_BINDING_PASS',reasons=reasons,gates=GATES)

def evidence_relation(s,c,root, pairs,basis):
    # Convenience for controlled test registry, not a production trust root.
    return dict(source=s.artifact,candidate=c.artifact,source_namespace=s.namespace,candidate_namespace=c.namespace,root=pin(root),pairs=pairs,basis=basis)

def refusal(s,sl,reason):
    return dict(source=sl,candidate=None,dispositions=[dict(source=s.identity(i),candidate=None,kind='UNRESOLVED') for i in range(len(s.records))],counts=None,descendants=None,selected=None,qualification='HOLD',reasons=[reason],gates=GATES)
