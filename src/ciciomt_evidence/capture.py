"""Bounded classic-PCAP evidence, not a writer or a native attack adapter runtime.
Frozen decoder is the measurement authority; container and complete lineage are separate.
"""
from dataclasses import dataclass, asdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import struct, sys, json, stat, os
import numpy as np
from .frozen import frozen
MAX_BYTES=32*1024*1024
MAX_PACKETS=20000
MAGICS={bytes.fromhex(m):v for m,v in [('d4c3b2a1',('<',10**6)),('a1b2c3d4',('>',10**6)),('4d3cb2a1',('<',10**9)),('a1b23c4d',('>',10**9))]}
PAD=dict(zip(frozen.FIELDS,(0.,0.,-1.,-1.,-1.,0.)))
class Hold(ValueError): pass
def require(ok, reason):
    if not ok: raise Hold(reason)
def digest(raw): return sha256(raw).hexdigest()
def pin(obj): return digest(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def f64(x): return struct.pack('>d',float(x)).hex()
@dataclass(frozen=True)
class Record:
    ordinal:int; seconds:int; fraction:int; resolution:int; caplen:int; origlen:int; frame:bytes; offset:int
    @property
    def ticks(self): return self.seconds*self.resolution+self.fraction
    @property
    def canonical_us(self):
        # dpkt classic reader uses float microseconds, Decimal nanoseconds.
        ts=(self.seconds+self.fraction/1e6 if self.resolution==10**6 else Decimal(self.seconds)+Decimal(self.fraction)/Decimal(10**9))
        return int(round(ts*1000000))
    @property
    def exact_us(self):
        q,r=divmod(self.ticks*10**6,self.resolution)
        return q+int(r*2>self.resolution or (r*2==self.resolution and q%2==1))
    def immutable(self): return (self.caplen,self.origlen,self.frame)
    def evidence(self):
        return dict(ordinal=self.ordinal,seconds=self.seconds,fraction=self.fraction,resolution=self.resolution,ticks=self.ticks,canonical_us=self.canonical_us,exact_us=self.exact_us,caplen=self.caplen,origlen=self.origlen,frame=self.frame.hex(),frame_sha256=digest(self.frame),offset=self.offset)
@dataclass(frozen=True)
class Capture:
    namespace:str; role:str; artifact:str; header:bytes; endian:str; resolution:int; snaplen:int; network:int; records:tuple
    def identity(self,i): return [self.namespace,self.role,self.artifact,i]
    def metadata(self): return dict(header=self.header.hex(),endian=self.endian,resolution=self.resolution,snaplen=self.snaplen,network=self.network,interface=0,container='classic-pcap',namespace=self.namespace,role=self.role,artifact=self.artifact)

def parse(raw,namespace,role):
    require(type(raw) is bytes and len(raw)<=MAX_BYTES,'CAPTURE_BYTE_LIMIT_OR_TYPE')
    require(type(namespace) is str and namespace and role in ('source','candidate'),'NAMESPACE_OR_ROLE')
    require(len(raw)>=24 and raw[:4] in MAGICS,'UNSUPPORTED_CONTAINER_OR_HEADER')
    endian,res=MAGICS[raw[:4]]; major,minor,zone,sig,snap,network=struct.unpack_from(endian+'HHiIII',raw,4)
    require((major,minor)==(2,4) and snap>0,'CAPTURE_HEADER')
    require(network==1,'UNSUPPORTED_LINKTYPE_OR_METADATA_FLAGS')
    records=[]; pos=24
    while pos<len(raw):
        require(len(records)<MAX_PACKETS and pos+16<=len(raw),'RECORD_HEADER_OR_COUNT_LIMIT')
        sec,frac,cap,orig=struct.unpack_from(endian+'IIII',raw,pos)
        require(frac<res and cap<=orig and cap<=snap and pos+16+cap<=len(raw),'INVALID_RECORD_GEOMETRY')
        records.append(Record(len(records),sec,frac,res,cap,orig,raw[pos+16:pos+16+cap],pos));pos+=16+cap
    return Capture(namespace,role,digest(raw),raw[:24],endian,res,snap,network,tuple(records))

def from_native_object(obj,namespace,role):
    # Exact documented PcapFlow/CaptureRecord attributes, no native import.
    require(type(obj.global_header) is bytes and len(obj.global_header)==24 and obj.global_header[:4] in MAGICS,'OBJECT_HEADER')
    endian,_=MAGICS[obj.global_header[:4]]; parts=[obj.global_header]; size=24
    for i,r in enumerate(obj.records):
        require(i<MAX_PACKETS and type(r.frame) is bytes,'OBJECT_RECORD')
        require(all(type(v) is int and 0<=v<2**32 for v in (r.seconds,r.fraction,r.original_length,len(r.frame))),'OBJECT_RECORD')
        size+=16+len(r.frame);require(size<=MAX_BYTES,'CAPTURE_BYTE_LIMIT')
        parts.extend((struct.pack(endian+'IIII',r.seconds,r.fraction,len(r.frame),r.original_length),r.frame))
    return parse(b''.join(parts),namespace,role)

def read_authorized(path,expected_sha,namespace,role):
    """Only caller's separately authorized bounded local pilot. No implicit scanning."""
    p=Path(path)
    with p.open('rb') as h:
        before=os.fstat(h.fileno());require(stat.S_ISREG(before.st_mode) and before.st_size<=MAX_BYTES,'FILE_LIMIT_OR_TYPE')
        raw=h.read(MAX_BYTES+1);after=os.fstat(h.fileno())
    require(len(raw)==before.st_size and (before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino),'FILE_CHANGED')
    require(digest(raw)==expected_sha,'FILE_HASH_MISMATCH')
    return parse(raw,namespace,role)

def reconstruct(c,anchors=None):
    anchors=anchors or {}; active={}; flows=[]; entries={}; order=sorted(c.records,key=lambda r:(r.canonical_us,r.ordinal)); issues=[]
    for rank,r in enumerate(order):
        p=frozen.decode_frame(frozen.Frame(r.canonical_us,r.ordinal,r.frame))
        e=dict(identity=c.identity(r.ordinal),rank=rank,raw=r.evidence(),flow=None,issue=None,decoded=None,qualifiers=[])
        entries[r.ordinal]=e
        if r.caplen!=r.origlen:e['qualifiers'].append('CAPTURE_TRUNCATION')
        if r.canonical_us!=r.exact_us:e['qualifiers'].append('CLOCK_QUANTIZATION_DISAGREEMENT')
        if isinstance(p,frozen.Issue):e['issue']=asdict(p);issues.append(r.ordinal);continue
        e['decoded']=asdict(p); key=p.bidirectional_key
        # All valid packets refresh state, even when not stored.
        for k,f in list(active.items()):
            if p.timestamp_us-f['last_us']>60_000_000:
                f['expiry']=dict(trigger=r.ordinal,gap_us=p.timestamp_us-f['last_us']);del active[k]
        if key not in active:
            anchor=anchors.get(key,p.endpoints[0]); require(anchor in p.endpoints,'ANCHOR_MISMATCH')
            f=dict(id=c.identity(r.ordinal),key=key,anchor=anchor,first_us=p.timestamp_us,last_us=p.timestamp_us,members=[],expiry=None,physical=[],applicability=[])
            active[key]=f;flows.append(f)
        f=active[key]; prior=f['last_us']; f['members'].append(r.ordinal);f['last_us']=p.timestamp_us;e['flow']=f['id']
        if len(f['physical'])<100:
            # same physical arithmetic as frozen; independently assembled membership
            iat=float(np.round((p.timestamp_us-prior)/1000.,3))
            f['physical'].append([float(p.pl),iat,float(p.endpoints[0]!=f['anchor']),float(p.win),float(p.flg),float(p.ttl)])
            f['applicability'].append([True,True,True,p.proto==6,p.proto==6,p.proto!=146 and ':' not in p.src])
    for f in flows:
        m=f['members']; n=min(len(m),20);f.update(observed=len(m),stored=min(len(m),100),visible=n,visible_members=m[:20],stored_only=m[20:100],overflow=m[100:],occupied=[True]*n+[False]*(20-n),first100_bits=[f64(x) for row in f['physical'] for x in row],first20_bits=[f64(x) for row in (f['physical'][:20]+[list(PAD.values())]*(20-n)) for x in row],window_applicability=f['applicability'][:20]+[[False]*6]*(20-n))
    return dict(capture=c.metadata(),entries=[entries[i] for i in range(len(c.records))],order=[r.ordinal for r in order],issues=issues,flows=flows,features=list(frozen.FIELDS))

def external_scratch(scratch_dir=None, *, registered_roots=()):
    """Resolve existing external storage without tempfile's implicit probes.

    Callers with registered data must supply every known registered root.
    No directory or file is created by this check.
    """
    scratch = Path(scratch_dir if scratch_dir is not None else (os.environ.get('TMPDIR') or '/tmp'))
    require(scratch.is_absolute() and scratch.is_dir(), 'EXPLICIT_SCRATCH_DIRECTORY_REQUIRED')
    scratch = scratch.resolve()
    # The configured root is also known when reviewing a standalone fixture
    # without registered descriptors. Never allocate inside it either.
    configured_root = os.environ.get('CICIOMT2024_ROOT')
    roots = tuple(registered_roots) + ((configured_root,) if configured_root else ())
    require(not any(scratch.is_relative_to(Path(root).resolve()) for root in roots),
            'SCRATCH_INSIDE_REGISTERED_COLLECTION')
    return scratch


def compare_frozen(c,ledger,anchors=None,frames=None,*,scratch_dir):
    # No implicit tempfile default at this boundary. Registered entry points
    # pass a directory already checked against their registered roots.
    require(scratch_dir is not None, 'EXPLICIT_SCRATCH_DIRECTORY_REQUIRED')
    scratch_dir = str(external_scratch(scratch_dir))
    # By first kept origin, never historical float-formatted IDs (can collide).
    audit=frozen.Audit(example_limit=MAX_PACKETS)
    def checked():
        if frames is None:
            yield from (frozen.Frame(r.canonical_us,r.ordinal,r.frame) for r in c.records);return
        count=0
        for count,frame in enumerate(frames,1):
            assert count<=len(c.records);r=c.records[count-1]
            assert (frame.timestamp_us,frame.ordinal,frame.data)==(r.canonical_us,r.ordinal,r.frame),'FROZEN_READER_OCCURRENCE_MISMATCH'
            yield frame
        assert count==len(c.records),'FROZEN_READER_COUNT_MISMATCH'
    rows=list(frozen.extract_rows(checked(),audit=audit,anchor_by_key=anchors,chunk_packets=257,scratch_dir=scratch_dir))
    fs={f['members'][0]:f for f in ledger['flows']};assert len(rows)==len(fs)
    for row in rows:
        f=fs.pop(row.origins[0][0]); w=frozen.to_model_window(row,pad_values=PAD)
        assert (row.bidirectional_key,row.anchor,row.observed_count,row.stored_count,row.beyond_100)==(f['key'],f['anchor'],f['observed'],f['stored'],len(f['overflow']))
        assert [x[0] for x in row.origins]==f['members'][:100]
        assert [list(x) for x in row.origins]==[[i,c.records[i].canonical_us,digest(c.records[i].frame)] for i in f['members'][:100]]
        assert [f64(x) for x in row.physical.flat]==f['first100_bits'] and [f64(x) for x in w.physical.flat]==f['first20_bits']
        assert w.occupied.tolist()==f['occupied'] and w.applicable.tolist()==f['window_applicability']
    assert not fs and audit.counts['raw_frames']==len(c.records) and audit.counts['decoded_packets']+len(ledger['issues'])==len(c.records)
    assert sorted([asdict(x) for x in audit.examples],key=lambda x:x['ordinal'])==[ledger['entries'][i]['issue'] for i in sorted(ledger['issues'])]
    return dict(status='PASS',rows=len(rows),occurrences=len(c.records),audit=dict(audit.counts),scope='pinned historical extractor, fixture Frames' if frames is None else 'pinned historical extractor, authorized read_pcap')
