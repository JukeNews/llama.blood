/* One-time authorized real GGUF mapping-only check.
   No model execution, inference, allocation of model into RAM, server, cache or network API.
   Compare actual Win32 file reads with actual bc_map_file/bc_buffer_read.
*/
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include "metal_bridge.h"

#define EXPECTED UINT64_C(7477208192)
#define GIB4 (UINT64_C(1)<<32)
static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
}
static uint64_t le64(const uint8_t *p) {
    return (uint64_t)le32(p)|((uint64_t)le32(p+4)<<32);
}
static bool read_at(HANDLE h,uint64_t pos,uint8_t *buffer,DWORD len) {
    LARGE_INTEGER off;off.QuadPart=(LONGLONG)pos;DWORD got=0;
    return SetFilePointerEx(h,off,NULL,FILE_BEGIN)&&ReadFile(h,buffer,len,&got,NULL)&&got==len;
}
#define REQUIRE(v,s) do { if(!(v)){fputs("FAIL: " s "\n",stderr);goto cleanup;} } while(0)
int main(int argc,char **argv) {
    if(argc!=2)return 2;
    USHORT process_machine=0,native_machine=0;
    if(!IsWow64Process2(GetCurrentProcess(),&process_machine,&native_machine)||process_machine!=IMAGE_FILE_MACHINE_UNKNOWN||native_machine!=IMAGE_FILE_MACHINE_AMD64)return 2;
    puts("host=0x8664 process_machine=0x0000 actual native Windows x64");
    int rc=1;HANDLE file=INVALID_HANDLE_VALUE;
    uint64_t dev=0,q=0,map=0,buf=0,len=0;
    unsigned compared=0;
    uint8_t a[64],b[64],header[24];
    wchar_t path[32768];
    int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,argv[1],-1,path,(int)(sizeof path/sizeof path[0]));
    REQUIRE(n>1,"valid UTF8 model path");
    // While both views are open, share-read excludes new writes and deletes.
    file=CreateFileW(path,GENERIC_READ,FILE_SHARE_READ,NULL,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,NULL);
    REQUIRE(file!=INVALID_HANDLE_VALUE,"open independent verified model handle");
    LARGE_INTEGER size;
    REQUIRE(GetFileSizeEx(file,&size)&&size.QuadPart==(LONGLONG)EXPECTED,"model logical size");
    REQUIRE(read_at(file,0,header,sizeof header)&&memcmp(header,"GGUF",4)==0,"GGUF magic and header readable");
    uint32_t version=le32(header+4);uint64_t tensors=le64(header+8),metadata=le64(header+16);
    REQUIRE((version==2||version==3)&&tensors>0&&metadata>0&&tensors<1000000&&metadata<1000000,"plausible GGUF header version/counts");
    REQUIRE(bc_device_open(&dev,&q)==0&&dev&&q,"open actual CPU bridge");
    REQUIRE(bc_map_file(dev,(const uint8_t *)argv[1],strlen(argv[1]),&map,&len)==0&&map&&len==EXPECTED,"bc_map_file full model mapping");
    const uint64_t offsets[]={0,UINT64_C(0x100000),GIB4-32,GIB4,GIB4+UINT64_C(0x1000),GIB4+(UINT64_C(2)<<30),EXPECTED-64};
    for(size_t i=0;i<sizeof offsets/sizeof offsets[0];++i){
        REQUIRE(read_at(file,offsets[i],a,sizeof a),"independent file range unreadable");
        REQUIRE(bc_buffer_read(map,offsets[i],b,sizeof b)==0&&memcmp(a,b,sizeof a)==0,"mapped range mismatch");
        ++compared;
    }
    REQUIRE(bc_buffer_new(dev,64,&buf)==0&&buf&&bc_buffer_copy(buf,0,map,GIB4-32,64)==0,"copy range straddling 4GiB into small buffer");
    REQUIRE(read_at(file,GIB4-32,a,sizeof a)&&bc_buffer_read(buf,0,b,sizeof b)==0&&memcmp(a,b,sizeof a)==0,"mapped copy mismatch");
    ++compared;
    REQUIRE(bc_buffer_read(map,EXPECTED-1,b,64)<0,"out-of-range model read accepted");
    REQUIRE(bc_buffer_write(map,GIB4,b,1)<0,"read-only mapped model write accepted");
    printf("real-mapping PASS bytes=%llu gguf_version=%u tensor_count=%llu metadata_count=%llu compared_ranges=%u range_bytes=64 bounds/read-only=2\n",
       (unsigned long long)len,(unsigned)version,(unsigned long long)tensors,(unsigned long long)metadata,compared);
    rc=0;
cleanup:
    if(buf)bc_release(buf);
    if(map)bc_release(map);
    if(q)bc_release(q);
    if(dev)bc_release(dev);
    if(file!=INVALID_HANDLE_VALUE&&!CloseHandle(file))rc=1;
    return rc;
}
