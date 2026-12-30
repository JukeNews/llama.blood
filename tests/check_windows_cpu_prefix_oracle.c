/* Tiny, model-free parked prefix regression for the exact optional Windows CPU bridge.
 * The C cache structs below are a test-only analogue of Graph.add_prefixes/swap_prefix
 * and Engine metadata. They are NOT a Blood Graph or inference execution proof. */
#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "metal_bridge.h"

enum { CAP = 4, LAYERS = 2, HEADS = 2, TOKEN = 6,
       HALF = CAP * LAYERS * HEADS * TOKEN, SLOTS = 3, MAX_OWNED = 12 };
typedef struct { uint64_t k, v; } Pair;
typedef struct {
    Pair shared, parked[SLOTS];
    unsigned n, park_n[SLOTS], graph_count, metadata_count;
} Cache;
typedef struct {
    uint64_t dev, queue, owned[MAX_OWNED];
    unsigned count, attempt, fail_at;
} Fixture;
static unsigned checks;
#define CHECK(x) do { checks++; if (!(x)) { \
    fprintf(stderr,"FAIL check %u line %d: %s\n", checks,__LINE__,#x); exit(1); } } while(0)
static void init(Fixture *f) {
    memset(f, 0, sizeof *f);
    CHECK(bc_device_open(&f->dev, &f->queue) == 0);
    CHECK(f->dev && f->queue && bc_device_info(f->dev, 2) == 0);
}
static unsigned alloc(Fixture *f, uint64_t size, uint64_t *out) {
    ++f->attempt;
    if (f->attempt == f->fail_at) return 0; /* injected wrapper failure, not real OOM */
    CHECK(f->count < MAX_OWNED);
    CHECK(bc_buffer_new(f->dev, size, out) == 0 && *out);
    for (unsigned i=0;i<f->count;++i) CHECK(f->owned[i] != *out);
    f->owned[f->count++] = *out;
    return 1;
}
static unsigned residency(Fixture *f, const uint64_t *handles, size_t n) {
    uint64_t r=0;
    ++f->attempt;
    if (f->attempt == f->fail_at) return 0; /* injected residency failure */
    CHECK(bc_residency_new(f->dev,f->queue,handles,n,&r)==0 && r);
    bc_release(r);
    return 1;
}
static void release_since(Fixture *f, unsigned from) {
    while (f->count > from) bc_release(f->owned[--f->count]);
}
static void finish(Fixture *f) {
    release_since(f,0);
    CHECK(bc_device_info(f->dev,2)==0);
    bc_release(f->queue);
    bc_release(f->dev);
}
static Pair pair(Fixture *f) {
    Pair p={0,0};
    CHECK(alloc(f,HALF,&p.k) && alloc(f,HALF,&p.v));
    return p;
}
static unsigned equal_pair(Pair a, Pair b) { return a.k == b.k && a.v == b.v; }
static unsigned off(unsigned layer,unsigned head,unsigned tok) {
    return ((layer*HEADS+head)*CAP+tok)*TOKEN;
}
static uint8_t oracle_byte(unsigned id,unsigned v,unsigned at) {
    return (uint8_t)(id*53 + v*19 + at*7 + 11);
}
static uint64_t handle(Pair p,unsigned v) { return v?p.v:p.k; }
static void fill(Pair p,unsigned id,uint8_t expect[2][HALF]) {
    for(unsigned v=0;v<2;v++) {
        uint8_t raw[HALF];
        CHECK(bc_buffer_read(handle(p,v),0,raw,HALF)==0);
        for(unsigned i=0;i<HALF;i++) { CHECK(raw[i]==0); expect[v][i]=oracle_byte(id,v,i); }
        CHECK(bc_buffer_write(handle(p,v),0,expect[v],HALF)==0);
    }
}
static void verify(Pair p,const uint8_t expect[2][HALF]) {
    for(unsigned v=0;v<2;v++) {
        uint8_t raw[HALF];
        CHECK(bc_buffer_read(handle(p,v),0,raw,HALF)==0);
        CHECK(memcmp(raw,expect[v],HALF)==0);
    }
}
static void swap_prefix(Cache *c,unsigned i) {
    CHECK(i<c->graph_count && i<c->metadata_count && c->park_n[i]<=CAP);
    Pair old=c->shared;
    unsigned n=c->n;
    c->shared=c->parked[i]; c->n=c->park_n[i];
    c->parked[i]=old; c->park_n[i]=n;
}
static void swap_isolation_and_bounds(void) {
    Fixture f; init(&f);
    Cache c={0}; Pair a=pair(&f), b=pair(&f), d=pair(&f);
    uint8_t expect[3][2][HALF];
    fill(a,0,expect[0]); fill(b,1,expect[1]); fill(d,2,expect[2]);
    c.shared=a; c.n=3; c.parked[0]=b; c.park_n[0]=1; c.parked[1]=d;
    c.park_n[1]=0; c.graph_count=c.metadata_count=2;
    CHECK(bc_device_info(f.dev,2)==6*HALF);
    swap_prefix(&c,0);
    CHECK(equal_pair(c.shared,b) && c.n==1 && equal_pair(c.parked[0],a) && c.park_n[0]==3);
    /* Simulate Graph.truncate: no write, so the backing bytes are retained.
       A later refill replaces only B's active token ranges. */
    c.n=0;verify(b,expect[1]);
    for(unsigned l=0;l<LAYERS;l++)for(unsigned v=0;v<2;v++)for(unsigned h=0;h<HEADS;h++) {
        for(unsigned t=0;t<2;t++) { unsigned at=off(l,h,t); uint8_t changed[TOKEN];
        for(unsigned k=0;k<TOKEN;k++)changed[k]=(uint8_t)(235-l*13-v*9-h*5-t*2-k);
        CHECK(bc_buffer_write(handle(c.shared,v),at,changed,TOKEN)==0);
        memcpy(expect[1][v]+at,changed,TOKEN); }
    }
    c.n=2;
    verify(a,expect[0]);verify(b,expect[1]);verify(d,expect[2]);
    swap_prefix(&c,1);
    CHECK(equal_pair(c.shared,d) && c.n==0 && equal_pair(c.parked[1],b) && c.park_n[1]==2);
    swap_prefix(&c,0);
    CHECK(equal_pair(c.shared,a) && c.n==3 && equal_pair(c.parked[0],d) && c.park_n[0]==0);
    verify(c.shared,expect[0]);verify(c.parked[0],expect[2]);verify(c.parked[1],expect[1]);
    CHECK(bc_device_info(f.dev,2)==6*HALF);

    /* Same logical run ordering as Graph.block_runs: layer, K/V, head, contiguous tokens.
       Independent oracle uses pattern bytes rather than round-tripping the same implementation. */
    uint64_t packed=0; enum { PACKED=2*LAYERS*2*HEADS*TOKEN };
    CHECK(alloc(&f,PACKED,&packed));
    unsigned pos=0;
    for(unsigned l=0;l<LAYERS;l++)for(unsigned v=0;v<2;v++)for(unsigned h=0;h<HEADS;h++){
        CHECK(bc_buffer_copy(packed,pos,handle(c.shared,v),off(l,h,1),2*TOKEN)==0);
        pos+=2*TOKEN;
    }
    uint8_t block[PACKED];CHECK(pos==PACKED);
    CHECK(bc_buffer_read(packed,0,block,PACKED)==0);pos=0;
    for(unsigned l=0;l<LAYERS;l++)for(unsigned v=0;v<2;v++)for(unsigned h=0;h<HEADS;h++)
        for(unsigned z=0;z<2*TOKEN;z++)CHECK(block[pos++]==oracle_byte(0,v,off(l,h,1)+z));
    CHECK(pos==PACKED);
    /* Test-only simulation of import to the independent C pair, at the end of
       its prefilled first two tokens. The actual API here is bc_buffer_copy. */
    swap_prefix(&c,0);CHECK(equal_pair(c.shared,d) && c.n==0);
    c.n=2; /* fixture's deterministic first two tokens are now logically prefilled */
    CHECK(c.n+2<=CAP);pos=0;
    for(unsigned l=0;l<LAYERS;l++)for(unsigned v=0;v<2;v++)for(unsigned h=0;h<HEADS;h++){
        CHECK(bc_buffer_copy(handle(c.shared,v),off(l,h,2),packed,pos,2*TOKEN)==0);
        for(unsigned z=0;z<2*TOKEN;z++)expect[2][v][off(l,h,2)+z]=oracle_byte(0,v,off(l,h,1)+z);
        pos+=2*TOKEN;
    }
    c.n+=2;CHECK(c.n==CAP);
    verify(d,expect[2]);verify(a,expect[0]);verify(b,expect[1]);

    /* Actual bridge bounds: refused writes and copies must not change either buffer;
       invalid reads must not touch the output. Exact-end zero-size operations are valid. */
    uint8_t poison[8], before[8];memset(poison,0x5a,sizeof poison);memcpy(before,poison,sizeof before);
    CHECK(bc_buffer_write(d.k,HALF-1,poison,2)!=0);
    CHECK(bc_buffer_write(d.k,UINT64_MAX,poison,1)!=0);
    CHECK(bc_buffer_write(d.k,HALF+1,poison,0)!=0);
    CHECK(bc_buffer_read(d.k,HALF-1,poison,2)!=0 && memcmp(poison,before,8)==0);
    CHECK(bc_buffer_read(d.k,UINT64_MAX,poison,1)!=0 && memcmp(poison,before,8)==0);
    CHECK(bc_buffer_copy(d.k,HALF-1,a.k,0,2)!=0);
    CHECK(bc_buffer_copy(d.k,0,a.k,UINT64_MAX,1)!=0);
    CHECK(bc_buffer_copy(d.k,0,a.k,HALF-1,2)!=0);
    CHECK(bc_buffer_copy(d.k,0,a.k,0,UINT64_MAX)!=0);
    CHECK(bc_buffer_write(d.k,HALF,poison,0)==0);
    CHECK(bc_buffer_read(d.k,HALF,poison,0)==0 && memcmp(poison,before,8)==0);
    CHECK(bc_buffer_copy(d.k,HALF,a.k,HALF,0)==0);
    verify(d,expect[2]);verify(a,expect[0]);verify(b,expect[1]);
    /* Overlap-safe actual copy in both directions. */
    uint8_t want[PACKED];memcpy(want,block,PACKED);
    memmove(want+5,want,17);CHECK(bc_buffer_copy(packed,5,packed,0,17)==0);
    memmove(want,want+5,17);CHECK(bc_buffer_copy(packed,0,packed,5,17)==0);
    CHECK(bc_buffer_read(packed,0,block,PACKED)==0 && memcmp(want,block,PACKED)==0);
    CHECK(bc_device_info(f.dev,2)==6*HALF+PACKED);
    finish(&f);
    puts("PASS actual Win32 CPU bridge: 3 K/V pairs, swaps, packed copy, bounds, overlap, release counts");
}

/* Reviewed upstream analogue intentionally reproduces non-transactional ordering.
   All handles remain tracked for safe test cleanup, unlike the missing rollback path. */
static unsigned expansion(Fixture *f,Cache *c,unsigned n,uint64_t limit,unsigned transactional){
    CHECK(n<=2 && c->graph_count+n<=SLOTS);
    uint64_t use=bc_device_info(f->dev,2), extra=(uint64_t)n*2*HALF;
    if(use>limit || extra>limit-use)return 0;
    unsigned saved=f->count;
    Pair staged[SLOTS]={{0,0}};uint64_t handles[2*SLOTS];unsigned k=0;
    for(unsigned i=0;i<n;i++){
        if(!alloc(f,HALF,&staged[i].k) || !alloc(f,HALF,&staged[i].v))goto fail;
        handles[k++]=staged[i].k;handles[k++]=staged[i].v;
        if(!transactional)c->parked[c->graph_count++]=staged[i];
    }
    if(!residency(f,handles,k))goto fail;
    if(transactional)for(unsigned i=0;i<n;i++)c->parked[c->graph_count++]=staged[i];
    c->metadata_count+=n;
    return 1;
fail:
    if(transactional)release_since(f,saved);
    return 0;
}
static void expansion_faults(void){
    /* Tiny allocation injection: first K, first V, second K, second V, residency.
       Assert both observed upstream analogue hazard AND a rollback-oriented alternative. */
    const unsigned partial_graph[]={0,0,1,1,2};
    const unsigned leaked_buffers[]={0,1,2,3,4};
    for(unsigned txn=0;txn<2;txn++){
        for(unsigned fail=1;fail<=5;fail++){
            Fixture f;init(&f);Cache c={0};c.shared=pair(&f);c.n=3;
            Pair orig=c.shared;f.attempt=0;f.fail_at=fail;
            uint64_t baseline=bc_device_info(f.dev,2);
            CHECK(!expansion(&f,&c,2,baseline+4*HALF,txn));
            CHECK(equal_pair(c.shared,orig) && c.n==3 && c.metadata_count==0);
            CHECK(c.graph_count==(txn?0:partial_graph[fail-1]));
            CHECK(bc_device_info(f.dev,2)==baseline+(txn?0:leaked_buffers[fail-1]*HALF));
            CHECK(f.count==2+(txn?0:leaked_buffers[fail-1]));
            if(txn){
                f.attempt=0;f.fail_at=0;
                CHECK(expansion(&f,&c,2,baseline+4*HALF,1));
                CHECK(c.graph_count==2 && c.metadata_count==2 && bc_device_info(f.dev,2)==baseline+4*HALF);
            }
            finish(&f);
        }
    }
    Fixture f;init(&f);Cache c={0};c.shared=pair(&f);
    uint64_t baseline=bc_device_info(f.dev,2);f.attempt=0;
    CHECK(!expansion(&f,&c,2,baseline+4*HALF-1,1));
    CHECK(f.attempt==0 && c.graph_count==0 && c.metadata_count==0 && bc_device_info(f.dev,2)==baseline);
    CHECK(expansion(&f,&c,2,baseline+4*HALF,1));
    CHECK(c.graph_count==2 && c.metadata_count==2 && f.count==6);
    finish(&f);
    puts("PASS test-only Graph/Engine analogue: five injected failures reproduce partial state; staged rollback/retry and budget checks preserve counts");
}
int main(void) {
    USHORT process=99,native=99;
    CHECK(IsWow64Process2(GetCurrentProcess(),&process,&native) && process==0 && native==IMAGE_FILE_MACHINE_AMD64);
    CHECK(sizeof(void*)==8);
    swap_isolation_and_bounds(); expansion_faults();
    printf("PASS prefix oracle: %u checks, native AMD64 process=%u host=%u; no model, Blood Graph execution, serving, or logits proof\n",checks,process,native);
    return 0;
}
