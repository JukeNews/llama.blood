/* White-box deterministic shared-device worker-pool regression.
   Compile this single translation unit, including the exact reviewed win_bridge.c.
   No model, user data, GPU, or repo changes. Run only in a disposable worker process.
   The old implementation allows submission B to start before A's generation is finished.
   Intended fix serializes bc_pool_run publication + execution + wait across callers.
*/
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include "win_bridge.c"
typedef struct {
    bc_pool *pool;
    HANDLE started;
    HANDLE entered;
    HANDLE release;
    volatile LONG arrivals;
    volatile LONG bad_threads;
} test_job;
static void test_callback(uint32_t tid,uint32_t n,void *ctx) {
    test_job *j=(test_job*)ctx;
    if(n!=2||tid>=2)InterlockedIncrement(&j->bad_threads);
    LONG count=InterlockedIncrement(&j->arrivals);
    if(count==1)SetEvent(j->entered);
    if(WaitForSingleObject(j->release,10000)!=WAIT_OBJECT_0)InterlockedIncrement(&j->bad_threads);
}
static DWORD WINAPI submit(LPVOID p) {
    test_job *j=(test_job*)p;
    SetEvent(j->started);
    bc_pool_run(j->pool,64,test_callback,j);
    return 0;
}
int main(void) {
    USHORT process_machine=0,native_machine=0;
    if(!IsWow64Process2(GetCurrentProcess(),&process_machine,&native_machine)||process_machine!=IMAGE_FILE_MACHINE_UNKNOWN||native_machine!=IMAGE_FILE_MACHINE_AMD64)return 2;
    puts("host=0x8664 process_machine=0x0000 actual native Windows x64");fflush(stdout);
    /* Restrict the test to two owned CPU workers, no global registry/config changes. */
    if(!SetEnvironmentVariableW(L"LLAMA_BLOOD_THREADS",L"2"))return 2;
    if(_putenv_s("LLAMA_BLOOD_THREADS","2")!=0)return 2;
    bc_pool *pool=bc_pool_create();
    if(!pool||pool->n_threads!=2)return 77;
    test_job a={0},b={0};a.pool=b.pool=pool;
    a.started=CreateEventW(NULL,TRUE,FALSE,NULL);a.entered=CreateEventW(NULL,TRUE,FALSE,NULL);a.release=CreateEventW(NULL,TRUE,FALSE,NULL);
    b.started=CreateEventW(NULL,TRUE,FALSE,NULL);b.entered=CreateEventW(NULL,TRUE,FALSE,NULL);b.release=CreateEventW(NULL,TRUE,FALSE,NULL);
    if(!a.started||!a.entered||!a.release||!b.started||!b.entered||!b.release)return 2;
    HANDLE t[2];
    t[0]=CreateThread(NULL,0,submit,&a,0,NULL);
    if(!t[0]||WaitForSingleObject(a.entered,5000)!=WAIT_OBJECT_0)return 2;
    /* Both A's caller and pool worker must hold their generation before B is submitted. */
    DWORD start=GetTickCount();
    while(InterlockedCompareExchange(&a.arrivals,0,0)!=2){
        if(GetTickCount()-start>5000){SetEvent(a.release);return 2;}
        Sleep(1);
    }
    t[1]=CreateThread(NULL,0,submit,&b,0,NULL);if(!t[1]){SetEvent(a.release);return 2;}
    if(WaitForSingleObject(b.started,5000)!=WAIT_OBJECT_0){SetEvent(a.release);SetEvent(b.release);return 77;}
    DWORD early=WaitForSingleObject(b.entered,1000);
    SetEvent(a.release);SetEvent(b.release);
    /* The unsafe generation may never finish. A bounded process exit is the test failure,
       not an attempt to repair any other process's threads or state. */
    if(early==WAIT_OBJECT_0){fprintf(stderr,"FAIL: second submission entered while first generation outstanding\n");fflush(stderr);ExitProcess(1);}
    if(early!=WAIT_TIMEOUT||WaitForMultipleObjects(2,t,TRUE,10000)!=WAIT_OBJECT_0){
        fprintf(stderr,"FAIL: shared-device submission timeout\n");fflush(stderr);ExitProcess(1);
    }
    bool pass=InterlockedCompareExchange(&a.arrivals,0,0)==2&&InterlockedCompareExchange(&b.arrivals,0,0)==2
              &&!a.bad_threads&&!b.bad_threads;
    CloseHandle(t[0]);CloseHandle(t[1]);
    CloseHandle(a.started);CloseHandle(a.entered);CloseHandle(a.release);CloseHandle(b.started);CloseHandle(b.entered);CloseHandle(b.release);
    bc_pool_destroy(pool);
    if(!pass){fprintf(stderr,"FAIL: incorrect worker generation/callback totals\n");return 1;}
    puts("PASS two serialized submissions, exactly one callback per caller/worker per generation");
    return 0;
}
