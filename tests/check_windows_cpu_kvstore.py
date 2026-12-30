"""Exercise the real Windows KV-store callable without Win32, model weights or inference.
Synthetic dispatch ABI has the exact slot & dispatch definitions; no Win32 API is called."""
import argparse,ctypes,hashlib,json,os,pathlib,struct,subprocess,sys,tempfile
p=argparse.ArgumentParser();p.add_argument('source',type=pathlib.Path);p.add_argument('--expect-clean',action='store_true');p.add_argument('--receipt',type=pathlib.Path);a=p.parse_args()
raw=a.source.read_bytes();src=raw.decode();h=hashlib.sha256(raw).hexdigest()
if h not in ('8b4b5308cbe6d02cfa5466e5394d259e7d744a0bae1c9d1acb5ccf8dba8028f1','3f29978016116d5ba6c9b1026005b34826ae3528b29b3461660534d86679cf85'):raise ValueError('Unexpected bridge source hash')
def take(begin,end):return src[src.index(begin):src.index(end,src.index(begin))]
sections=[take('static inline uint16_t bc_f32_to_f16','static inline float bc_load_half'), 'typedef struct bc_pipe_s bc_pipe;\n'+take('#define BC_MAX_SLOTS','typedef struct {\n    bc_obj base;\n    bc_dev *dev;\n    bc_dispatch *ops;'), take('typedef struct { uint32_t n_rows, n_heads, head_dim, head_stride;','typedef struct { uint32_t n, n_rows, row_bytes;'),take('static inline void bc_np_cos_sin','// ---- Kernel execution'),take('static void bc_run_kv_store','static void bc_run_swiglu')]
wrap='''
#ifdef _WIN32
__declspec(dllexport)
#endif
void synthetic_kv(int split,const float *k,const float *v,uint16_t *kc,uint16_t *vc,const float *freq,const uint32_t *pos,const uint32_t *rowbase,const uint32_t *params) {
    bc_dispatch d = {0}; d.slots[0].ptr=(uint8_t*)k; d.slots[1].ptr=(uint8_t*)v; d.slots[2].ptr=(uint8_t*)kc; d.slots[3].ptr=(uint8_t*)vc; d.slots[4].ptr=(uint8_t*)freq; d.slots[5].ptr=(uint8_t*)pos; d.slots[6].ptr=(uint8_t*)rowbase;
    memcpy(d.slots[7].u32s,params,4*sizeof(uint32_t)); bc_run_kv_store(&d,split!=0);
}
'''
def f(bits):return struct.unpack('<f',struct.pack('<I',bits))[0]
def half(x):return struct.unpack('<H',struct.pack('<e',x))[0]
with tempfile.TemporaryDirectory() as work:
    wd=pathlib.Path(work);(wd/'kv.c').write_text('#include <stdbool.h>\n#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <math.h>\n'+'\n'.join(sections)+wrap)
    if os.name=='nt':fn='kv.dll';cmd=[os.environ.get('CC','cl'),'/nologo','/std:c11','/LD','/O2','kv.c','/link','/OUT:'+fn]
    else:fn='kv.so';cmd=[os.environ.get('CC','cc'),'-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC','kv.c','-lm','-o',fn]
    subprocess.run(cmd,cwd=wd,check=True);lib=ctypes.CDLL(str(wd/fn));func=lib.synthetic_kv
    F=ctypes.c_float;U=ctypes.c_uint32;H=ctypes.c_uint16;P=ctypes.POINTER
    func.argtypes=[ctypes.c_int,P(F),P(F),P(H),P(H),P(F),P(U),P(U),P(U)];func.restype=None
    vals=[0x33000000,0x33000001,0x34200001,0x34900001,0x387fffff,0x38800000,0x3f800000,0x477fe000]
    vals+= [u|0x80000000 for u in vals]
    disps=[];bad=padbad=comp=totalpad=0
    for split in (0,1):
        rows,heads,dim,stride=2,2,8,12;n=rows*heads*dim;length=68;rowbase=[3,37]
        ks=[f(vals[i%len(vals)]) for i in range(n)];vs=[f(vals[(i*5+1)%len(vals)]) for i in range(n)]
        kc=(H*length)(*[0xa55a]*length);vc=(H*length)(*[0xa55a]*length)
        func(split,(F*n)(*ks),(F*n)(*vs),kc,vc,(F*(dim//2))(*[1]*(dim//2)),(U*rows)(0,0),(U*rows)(*rowbase),(U*4)(rows,heads,dim,stride))
        kexp={};vexp={}
        for row in range(rows):
            for head in range(heads):
                for j in range(dim):
                    so=(row*heads+head)*dim+j;di=rowbase[row]+head*stride+j;kexp[di]=half(ks[so]);vexp[di]=half(vs[so])
        mismatches=sum(kc[i]!=x for i,x in kexp.items())+sum(vc[i]!=x for i,x in vexp.items())
        pads=sum(kc[i]!=0xa55a or vc[i]!=0xa55a for i in range(length) if i not in kexp)
        disps.append(dict(layout=['interleaved','split'][split],key_mismatches=sum(kc[i]!=x for i,x in kexp.items()),value_mismatches=sum(vc[i]!=x for i,x in vexp.items()),padding_positions_changed=pads))
        bad+=mismatches;padbad+=pads;comp+=2*len(kexp);totalpad+=length-len(kexp)
    rec=dict(platform=sys.platform,position=0,source_sha256=h,kernel_sha256=hashlib.sha256(sections[-1].encode()).hexdigest(),dispatches=disps,cache_writes_checked=comp,cache_mismatches=bad,padding_positions_checked_both_buffers=totalpad,padding_mismatches=padbad)
    s=json.dumps(rec,indent=2,sort_keys=True)+'\n';print(s,end='')
    if a.receipt:a.receipt.write_text(s)
    if os.name=='nt':
        import _ctypes
        _ctypes.FreeLibrary(lib._handle)
    if a.expect_clean and (bad or padbad):sys.exit(1)
