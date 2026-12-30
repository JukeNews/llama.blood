"""Check the two scalar half conversion helpers from the named source. Not a Windows bridge execution."""
import argparse,ctypes,hashlib,json,os,pathlib,random,struct,subprocess,sys,tempfile
p=argparse.ArgumentParser();p.add_argument('source',type=pathlib.Path);p.add_argument('--compiler',default=os.environ.get('CC','cl' if os.name=='nt' else 'cc'));p.add_argument('--expect-clean',action='store_true');p.add_argument('--receipt',type=pathlib.Path);a=p.parse_args()
data=a.source.read_bytes();
if hashlib.sha256(data).hexdigest() not in ('8b4b5308cbe6d02cfa5466e5394d259e7d744a0bae1c9d1acb5ccf8dba8028f1','ab589a0c334f9d79206118e9456d8d27fa9e9ab65dc0145128aca65810ff110b'):raise ValueError('Unexpected bridge source hash')
src=data.decode();start=src.index('static inline float bc_f16_to_f32(');end=src.index('static inline float bc_load_half(',start);segment=src[start:end]
def fbits(x): return struct.unpack('<I',struct.pack('<f',x))[0]
def f32(x): return struct.unpack('<f',struct.pack('<I',x))[0]
def f16(h): return struct.unpack('<e',struct.pack('<H',h))[0]
def oracle(u):
    try:return struct.unpack('<H',struct.pack('<e',f32(u)))[0]
    except OverflowError:return 0xfc00 if u>>31 else 0x7c00
def cases():
    for h in range(0x7bff):
        mid=fbits((f16(h)+f16(h+1))*0.5)
        for off in (-1,0,1):
            for sign in (0,0x80000000):yield (mid+off)|sign
    for u in (0,1,0x7f7fffff,0x7f800000,0x477fefff,0x477ff000,0x477ff001):
        for sign in (0,0x80000000):yield u|sign
    rng=random.Random(1729)
    for _ in range(50000):yield rng.getrandbits(32)
with tempfile.TemporaryDirectory() as work:
    wd=pathlib.Path(work);(wd/'helpers.c').write_text('#include <stdint.h>\n#include <string.h>\n#ifdef _WIN32\n#define SYM __declspec(dllexport)\n#else\n#define SYM\n#endif\n'+segment+'\nSYM uint16_t pack_bits(uint32_t x){float f;memcpy(&f,&x,4);return bc_f32_to_f16(f);}\nSYM uint32_t unpack_bits(uint16_t h){float f=bc_f16_to_f32(h);uint32_t x;memcpy(&x,&f,4);return x;}\n')
    if os.name=='nt':libfile='helpers.dll';cmd=[a.compiler,'/nologo','/LD','/O2','/std:c11','helpers.c','/link','/OUT:'+libfile]
    else:libfile='helpers.so';cmd=[a.compiler,'-std=c11','-Wall','-Wextra','-Werror','-O2','-shared','-fPIC','helpers.c','-o',libfile]
    subprocess.run(cmd,cwd=wd,check=True);dll=ctypes.CDLL(str(wd/libfile))
    pk=dll.pack_bits;pk.argtypes=[ctypes.c_uint32];pk.restype=ctypes.c_uint16
    up=dll.unpack_bits;up.argtypes=[ctypes.c_uint16];up.restype=ctypes.c_uint32
    count=bad=ubad=nan=0;examples=[];sha=hashlib.sha256();testsha=hashlib.sha256();normsha=hashlib.sha256();oraclesha=hashlib.sha256()
    for h in range(65536):
        val=up(h)
        if (h&0x7fff)>0x7c00:ok=(val&0x7fffffff)>0x7f800000 and val>>31==h>>15
        else:ok=val==fbits(f16(h))
        ubad+=not ok
    for u in cases():
        got=pk(u);want=oracle(u);count+=1
        if (u&0x7fffffff)>0x7f800000:ok=(got&0x7fff)>0x7c00 and got>>15==u>>31;nan+=1
        else:ok=want==got
        sha.update(struct.pack('<IH',u,want));testsha.update(struct.pack('<IH',u,got))
        def norm(h): return (h&0x8000)|0x7e00 if (h&0x7fff)>0x7c00 else h
        normsha.update(struct.pack('<IH',u,norm(got)));oraclesha.update(struct.pack('<IH',u,norm(want)))
        if not ok:
            bad+=1
            if len(examples)<8:examples.append([f'0x{v:x}' for v in (u,got,want)])
    result=dict(platform=sys.platform,compiler=a.compiler,python=sys.version.split()[0],source_git_blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest(),source_sha256=hashlib.sha256(data).hexdigest(),helper_sha256=hashlib.sha256(segment.encode()).hexdigest(),unpack_cases=65536,unpack_mismatches=ubad,pack_cases=count,pack_exact_nonnan=count-nan,pack_nan_class_and_sign=nan,pack_mismatches=bad,oracle_sha256=sha.hexdigest(),observed_sha256=testsha.hexdigest(),normalized_observed_sha256=normsha.hexdigest(),normalized_oracle_sha256=oraclesha.hexdigest(),first_mismatches_input_got_want=examples)
    content=json.dumps(result,sort_keys=True,indent=2)+'\n';print(content,end='')
    if a.receipt:a.receipt.write_text(content)
    if os.name=='nt':
        import _ctypes
        _ctypes.FreeLibrary(dll._handle)
    if a.expect_clean and (bad or ubad):sys.exit(1)
