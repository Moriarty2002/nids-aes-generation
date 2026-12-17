"""Read-only actual native interface schemas, bounded qualification only.
No imports of attack implementations, no packet construction or output repair.
"""
from .capture import *
from .binding import GATES, scope, bind
from collections.abc import Mapping
import math
REQUIRED={'timestamp','direction','payload','seq','ack','flags'}

def mapping_snapshot(rows,namespace,role):
    require(type(rows) in (list,tuple) and 0<len(rows)<=MAX_PACKETS,'MAPPING_SEQUENCE')
    require(role in ('source','candidate') and type(namespace) is str and namespace,'MAPPING_IDENTITY')
    out=[]
    for r in rows:
        require(isinstance(r,Mapping) and set(r)==REQUIRED,'MAPPING_SCHEMA_OR_EXTRA_METADATA_UNSUPPORTED')
        require(type(r['timestamp']) in (int,float),'MAPPING_TIMESTAMP')
        require(type(r['timestamp']) is float or -2**53<=r['timestamp']<=2**53,'MAPPING_TIMESTAMP_INTEGER_PRECISION')
        require(math.isfinite(float(r['timestamp'])),'MAPPING_TIMESTAMP')
        require(type(r['direction']) is int and r['direction'] in (0,1) and type(r['payload']) is bytes and len(r['payload'])<=65535,'MAPPING_FIELD')
        require(all(type(r[k]) is int and 0<=r[k]<2**32 for k in ('seq','ack')) and type(r['flags']) is str and len(r['flags'])<=32,'MAPPING_FIELD')
        out.append(dict(timestamp_type=type(r['timestamp']).__name__,timestamp_value=str(r['timestamp']),timestamp_f64=f64(r['timestamp']),direction=r['direction'],payload=r['payload'].hex(),seq=r['seq'],ack=r['ack'],flags=r['flags']))
    require(all(float(a['timestamp_value'])<=float(b['timestamp_value']) for a,b in zip(out,out[1:])),'MAPPING_ORDER')
    artifact=pin(out);return dict(namespace=namespace,role=role,artifact=artifact,entries=[dict(identity=[namespace,role,artifact,i],**r) for i,r in enumerate(out)])

def checksum_valid(b):
    if len(b)%2:b+=b'\0'
    v=sum(struct.unpack('!'+str(len(b)//2)+'H',b))
    while v>>16:v=(v&65535)+(v>>16)
    return v==65535

def ethernet_ipv4_trailing_bytes(frame: bytes, *, ihl5: bool = False) -> int:
    """Count captured bytes outside an Ethernet IPv4 datagram.

    Original PCAP frames can include an Ethernet trailer. It is not IP data,
    but remains part of the immutable captured frame and canonical PL.
    Method-specific protocol requirements are checked by the native adapter.
    """
    require(isinstance(frame, bytes) and len(frame) >= 34
            and frame[12:14] == b'\x08\x00', 'ETHERNET_IPV4_CAPTURE_REQUIRED')
    first = frame[14]
    ihl = (first & 15) * 4
    total = struct.unpack_from('!H', frame, 16)[0]
    require(first >> 4 == 4 and 20 <= ihl <= 60
            and (not ihl5 or ihl == 20)
            and ihl <= total <= len(frame) - 14,
            'ETHERNET_IPV4_CAPTURE_LENGTH')
    return len(frame) - 14 - total


def tcp_projection(c,ledger,slots,endpoint=None,strict_pcap=False):
    # slots independently derived from full canonical target membership.
    require(slots and slots==[i for i in ledger['order'] if i in set(slots)],'SLOT_ORDER')
    parsed=[]
    for i in slots:
        r=c.records[i];b=r.frame;d=ledger['entries'][i]['decoded'];require(d and d['proto']==6 and r.caplen==r.origlen and b[12:14]==b'\x08\x00','TCP_PROFILE')
        start=14+(b[14]&15)*4;end=14+struct.unpack_from('!H',b,16)[0];off=(b[start+12]>>4)*4;flags=d['flg'];require(end<=len(b) and start+off<=end,'TCP_GEOMETRY')
        payload=b[start+off:end];seq,ack=struct.unpack_from('!II',b,start+4)
        if strict_pcap:
            require(end==len(b) and flags&~24==0 and d['sport'] and d['dport'] and checksum_valid(b[14:start]) and checksum_valid(b[26:34]+struct.pack('!BBH',0,6,end-start)+b[start:end]),'MIRAGE_CHECKSUM_OR_PROFILE')
        ep=(d['src'],d['sport']);parsed.append((r,d,ep,payload,seq,ack,flags))
    native_sender=next((x[2] for x in parsed if x[3]),None)
    if endpoint is None: endpoint=native_sender
    if strict_pcap: require(endpoint==native_sender,'MIRAGE_NATIVE_SENDER_MISMATCH')
    require(endpoint is not None and all(endpoint in ((d['src'],d['sport']),(d['dst'],d['dport'])) for _,d,*_ in parsed),'NATIVE_ENDPOINT_UNRESOLVED')
    rows=[dict(timestamp=r.seconds+r.fraction/r.resolution,direction=int(ep!=endpoint),payload=p,seq=seq,ack=ack,flags=('A' if flags&16 else '')+('P' if flags&8 else '') if strict_pcap else ''.join(ch for bit,ch in ((16,'A'),(8,'P'),(1,'F'),(2,'S'),(4,'R'),(32,'U'),(64,'E'),(128,'C'),(256,'N')) if flags&bit)) for r,d,ep,p,seq,ack,flags in parsed]
    return rows,endpoint

def _values(s): return [{k:v for k,v in r.items() if k!='identity'} for r in s['entries']]
def _time(r):return float(r['timestamp_value'])
def _without(r,*keys):return {k:v for k,v in r.items() if k not in keys}
CLOCK=('timestamp_type','timestamp_value','timestamp_f64')
def ack_blocks(rows):
    blocks=[];run=[]
    for i,r in enumerate(rows):
        if r['direction']==0:
            require(not set(r['flags'])-{'A','P'} and 1<=len(bytes.fromhex(r['payload']))<=1460,'MIRAGE_ACK_PROFILE')
            if run:
                a=rows[run[-1]];require(r['seq']==(a['seq']+len(bytes.fromhex(a['payload'])))%2**32,'MIRAGE_RETRANSMISSION_OR_GAP')
            run.append(i)
        elif run:
            a=rows[run[-1]];require('A' in r['flags'] and not r['payload'] and r['ack']==(a['seq']+len(bytes.fromhex(a['payload'])))%2**32,'MIRAGE_ACK_BOUNDARY');blocks.append(run);run=[]
    require(blocks and not run,'MIRAGE_ACK_INCOMPLETE');return blocks

def mapping_evidence(method,s,sl,root,root_pin,before,after,*,endpoint,source_slots,byte_delta=4,max_packets=None):
    require(sl==reconstruct(s),'INVENTORY_MISMATCH')
    require(method in ('Mirage','TANTRA','DummyPCAPMutator') and root['method']==method and pin(root)==root_pin and root==scope(s,sl,method,root['F'][0],root['E'],root['insert'],root['protected_retime']),'ROOT_MISMATCH')
    require(source_slots==root['F'],'INCOMPLETE_OR_REORDERED_SOURCE_SLOTS')
    expected,ep=tcp_projection(s,sl,source_slots,endpoint,strict_pcap=(method=='Mirage'))
    require(endpoint is not None,'NATIVE_ENDPOINT_MISSING')
    a=mapping_snapshot(before,s.namespace+'/mapping','source');b=mapping_snapshot(after,s.namespace+'/mapping-candidate','candidate');x,y=_values(a),_values(b)
    require(x==_values(mapping_snapshot(expected,'independent-projection','source')),'SOURCE_MAPPING_MISMATCH')
    require(len(x)==len(y),'MAPPING_CARDINALITY')
    E=set(root['E']);F=root['F']; changed=[i for i,(u,v) in enumerate(zip(x,y)) if u!=v]
    require(all(F[i] in E or (root['protected_retime'] and _without(x[i],*CLOCK)==_without(y[i],*CLOCK)) for i in changed),'MAPPING_CHANGE_OUTSIDE_E')
    if method=='DummyPCAPMutator':
        require(type(byte_delta) is int and byte_delta==4 and (max_packets is None or type(max_packets) is int and max_packets>=0),'CONFIG_UNSUPPORTED')
        eligible=[i for i,u in enumerate(x) if u['direction']==0 and u['payload']]
        if max_packets is not None:eligible=eligible[:max_packets]
        require(changed==eligible or not changed,'DUMMY_BUDGET_OR_SLOT')
        for i in changed:require(_without(x[i],'payload')==_without(y[i],'payload') and y[i]['payload']==x[i]['payload']+'4e'*byte_delta,'DUMMY_PAYLOAD_CONTRACT')
    elif method=='TANTRA':
        require(all(len(bytes.fromhex(u['payload']))<=1460 for u in x+y),'TANTRA_MAX_PAYLOAD')
        if changed:require(len(x)>50,'TANTRA_WINDOW')
        carry=0.
        for i,(u,v) in enumerate(zip(x,y)):
            require(_without(u,*CLOCK)==_without(v,*CLOCK) and _time(v)>=_time(u),'TANTRA_IMMUTABILITY_OR_ADVANCE')
            if i<50 or u['direction']==1:require(u==v,'TANTRA_ANCHOR')
            delta=_time(v)-_time(u)
            if u['direction']==1:carry=0.
            else:require(delta>=carry,'TANTRA_DELAY_CARRY');carry=delta
            nxt=next((_time(w) for w in x[i+1:] if w['direction']==1),math.inf);require(_time(v)<=nxt,'TANTRA_RESPONSE_CROSSING')
    else:
        blocks=ack_blocks(x);require(ack_blocks(y)==blocks,'MIRAGE_BLOCK_CHANGE')
        allowed={i for block in blocks if len(block)>=2 and max(block)<20 for i in block}
        require(set(changed)<=allowed,'MIRAGE_PREFIX_OR_BLOCK')
        for i in changed:require(_without(x[i],'payload','seq',*CLOCK)==_without(y[i],'payload','seq',*CLOCK),'MIRAGE_METADATA')
        for block in blocks:
            require(''.join(x[i]['payload'] for i in block)==''.join(y[i]['payload'] for i in block),'MIRAGE_STREAM')
            require(x[block[0]]['payload']==y[block[0]]['payload'] and x[block[0]]['seq']==y[block[0]]['seq'] and all(_time(x[i])==_time(y[i]) for i in (block[0],block[-1])),'MIRAGE_BOUNDARIES')
    # A mapping slot is not a physical packet. No frame, caplen, TTL, chronology or flow descendants fabricated.
    return dict(method=method,root_pin=root_pin,source_mapping=a,candidate_mapping=b,source_inventory=sl,source_links=[dict(physical=s.identity(i),mapping=a['entries'][j]['identity'],candidate_slot=b['entries'][j]['identity']) for j,i in enumerate(F)],changed_slots=changed,context_physical_candidate=None,physical_candidate=None,physical_descendants=None,physical_counts=None,mapping_counts=dict(source=len(x),candidate=len(y),retained=len(x)-len(changed),changed=len(changed),new=0,deleted=0),qualification='BOUNDED_MAPPING_SCHEMA_PASS',physical_status='HOLD_MAPPING_ONLY',gates=GATES)

def physical_method(method,s,c,receipt,endpoint=None):
    # Reconstruct and rebind, never consume candidate-reported ledger or verdict.
    expected=bind(s,c,reconstruct(s),reconstruct(c),receipt['scope'],receipt['root_pin'],receipt['relation'],receipt['relation_pin'])
    require(all(receipt.get(k)==v for k,v in expected.items()),'RECEIPT_MISMATCH')
    require(receipt['scope']['method']==method and receipt['source']['capture']['artifact']==s.artifact and receipt['candidate']['capture']['artifact']==c.artifact,'METHOD_RECEIPT_BINDING')
    F=receipt['scope']['F']; links={d['source'][-1]:d['candidate'][-1] for d in receipt['dispositions'] if d['source'] is not None};new=[d['candidate'][-1] for d in receipt['dispositions'] if d['kind']=='NEW'];sl,cl=receipt['source'],receipt['candidate']
    if method=='DeepRed':
        require(endpoint is not None,'NATIVE_ENDPOINT_MISSING')
        require(all(s.records[i]==c.records[links[i]] for i in F) and all(i==links[i] for i in receipt['scope']['U']),'DEEPRED_PREFIX')
        # Native artifact is a single complete target, raw record order preserved.
        require(F==sorted(F),'DEEPRED_RAW_CANONICAL_ORDER')
        def udp(cap,ledger,i):
            r=cap.records[i];d=ledger['entries'][i]['decoded'];b=r.frame
            require(d and d['proto']==17 and b[12:15]==b'\x08\x00\x45' and d['sport'] and d['dport'] and d['ttl'] and r.caplen==r.origlen and len(b)==14+struct.unpack_from('!H',b,16)[0],'DEEPRED_UDP_PROFILE')
            return r,d,b,len(b)-14
        records=[udp(s,sl,i) for i in F];require((records[0][1]['src'],records[0][1]['sport'])==endpoint,'DEEPRED_ENDPOINT')
        require(records[0][1]['dst']!=endpoint[0],'DEEPRED_ENDPOINT');template=next(x for x in reversed(records) if (x[1]['src'],x[1]['sport'])==endpoint); tb=template[2]
        require(len(new)<=4,'DEEPRED_COUNT');sizes=[]
        for n,j in enumerate(new,1):
            r,d,b,size=udp(c,cl,j); sizes.append(size)
            require(b[:14]==tb[:14] and b[15]==tb[15] and b[22]==tb[22] and b[26:38]==tb[26:38] and struct.unpack_from('!H',b,18)[0]==(struct.unpack_from('!H',tb,18)[0]+n)%65536 and b[20:22]==b'\x40\x00' and b[40:42]!=b'\0\0','DEEPRED_TEMPLATE')
            require(28<=size<=1500 and (d['src'],d['sport'])==endpoint and not any(b[42:]) and checksum_valid(b[14:34]) and checksum_valid(b[26:34]+struct.pack('!BBH',0,17,len(b)-34)+b[34:]),'DEEPRED_INSERT_GEOMETRY')
        require(sum(sizes)<=512,'DEEPRED_BYTE_BUDGET');require(new==list(range(len(s.records),len(c.records))),'DEEPRED_INSERT_SUFFIX')
        if new:require(all(c.records[j].ticks==s.records[F[-1]].ticks+n for n,j in enumerate(new,1)),'DEEPRED_TICK_SEQUENCE')
        return dict(method=method,qualification='BOUNDED_FORMAT_PASS',native_objective='NOT_VERIFIED',gates=GATES)
    if method=='Mirage':
        require(not new and F==sorted(F) and [links[i] for i in F]==sorted(links[i] for i in F),'MIRAGE_RAW_SLOT_ORDER')
        before,ep=tcp_projection(s,sl,F,endpoint,True);after,_=tcp_projection(c,cl,[links[i] for i in F],ep,True)
        # Exact no-op or byte-preserving retiming only. Native stream equality is not physical lineage.
        require(all(s.records[i].immutable()==c.records[links[i]].immutable() for i in F),'MIRAGE_RESEGMENTATION_PHYSICAL_HOLD')
        me=mapping_evidence(method,s,sl,receipt['scope'],receipt['root_pin'],before,after,endpoint=ep,source_slots=F)
        return dict(method=method,qualification='BOUNDED_FORMAT_PASS',mapping=me,gates=GATES)
    raise Hold('NATIVE_MAPPING_ONLY_NO_PHYSICAL_ADAPTER')
