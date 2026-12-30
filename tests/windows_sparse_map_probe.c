/* Independent synthetic Win32 >4-GiB mapping test for llama.blood bc_*.
   No model weights, network, GPU, or >8 MiB physical allocation.
   Link against the exact reviewed win_bridge.c and metal_bridge.h.
   Exit 77 = blocked: filesystem cannot create/verify sparse fixture.
*/
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winioctl.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>
#include "metal_bridge.h"

#define GIB4 (UINT64_C(1) << 32)
#define LENGTH (GIB4 + UINT64_C(2097184))
#define LIMIT (UINT64_C(8) << 20)
typedef struct {uint64_t at;uint8_t bytes[16];} mark;
static const mark marks[]={
  {UINT64_C(0x100),{1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31}},
  {GIB4-8,{11,22,33,44,55,66,77,88,99,110,121,132,143,154,165,176}},
  {GIB4+0x1234,{0x37,0x16,0x59,0x28,0xff,0x08,0x81,0xa4,0xd1,0,0x72,0x9f,0x8c,0x41,0xa1,0xb8}},
  {LENGTH-16,{199,188,177,166,155,144,133,122,111,100,90,80,70,60,50,40}}
};
static int position(HANDLE h,uint64_t at) {
  LARGE_INTEGER off;off.QuadPart=(LONGLONG)at;
  return SetFilePointerEx(h,off,NULL,FILE_BEGIN)!=0;
}
static bool disk_bytes(const wchar_t *p,uint64_t *out) {
  DWORD hi=0;SetLastError(NO_ERROR);DWORD lo=GetCompressedFileSizeW(p,&hi);
  if(lo==INVALID_FILE_SIZE&&GetLastError()!=NO_ERROR)return false;
  *out=((uint64_t)hi<<32)|lo;return true;
}
static bool full_write(HANDLE h,const mark *m) {
  DWORD written=0;
  return position(h,m->at)&&WriteFile(h,m->bytes,(DWORD)sizeof m->bytes,&written,NULL)&&written==sizeof m->bytes;
}
static bool read_equal(uint64_t map,const mark *m) {
  uint8_t data[16]={0};
  return bc_buffer_read(map,m->at,data,sizeof data)==0&&memcmp(data,m->bytes,sizeof data)==0;
}
static bool clean_file(const wchar_t *path) {
  for(unsigned i=0;i<30;++i){
    if(DeleteFileW(path))return true;
    DWORD e=GetLastError();
    if(e==ERROR_FILE_NOT_FOUND)return true;
    if(e!=ERROR_ACCESS_DENIED&&e!=ERROR_SHARING_VIOLATION)return false;
    Sleep(100);
  }
  return false;
}
static void bridge_error(const char *label) {
  uint8_t b[256]={0};uint64_t n=bc_last_error(b,sizeof b-1);
  if(n>=sizeof b)n=sizeof b-1;
  b[n]=0;
  /* Only bridge messages; avoid printing source/user paths by convention. */
  (void)b;fprintf(stderr,"%s: bridge refused operation\n",label);
}
#define REQUIRE(x,reason) do{if(!(x)){fprintf(stderr,"FAIL: %s\n",reason);goto cleanup;}}while(0)
int main(int argc,char **argv) {
  /* Optional strict-path negatives are separate from the mapping result. */
  bool strict=(argc==2&&strcmp(argv[1],"--strict-path")==0);
  if(argc!=1&&!strict)return 2;
  USHORT process_machine=0,native_machine=0;
  if(!IsWow64Process2(GetCurrentProcess(),&process_machine,&native_machine)||process_machine!=IMAGE_FILE_MACHINE_UNKNOWN||native_machine!=IMAGE_FILE_MACHINE_AMD64)return 2;
  puts("host=0x8664 process_machine=0x0000 actual native Windows x64");
  wchar_t temp[32768],dir[32768],path[32768];char utf8[32768];
  dir[0]=path[0]=0;
  DWORD n=GetTempPathW((DWORD)(sizeof temp/sizeof temp[0]),temp);if(!n||n>=32700)return 2;
  LARGE_INTEGER tick;if(!QueryPerformanceCounter(&tick))return 2;
  int count=swprintf(dir,sizeof dir/sizeof dir[0],L"%lsllama-blood-sparse-%lu-%llu",temp,(unsigned long)GetCurrentProcessId(),(unsigned long long)tick.QuadPart);
  if(count<=0||(size_t)count>=sizeof dir/sizeof dir[0]-32||!CreateDirectoryW(dir,NULL))return 2;
  count=swprintf(path,sizeof path/sizeof path[0],L"%ls\\model \u00e9 \u6d4b\u8bd5 \ufffd.bin",dir);
  int rc=1;HANDLE file=INVALID_HANDLE_VALUE;uint64_t dev=0,queue=0,map=0,buf=0,got=0,physical=0,logical=0;
  unsigned reads=0;bool created=false;
  REQUIRE(count>0&&(size_t)count<sizeof path/sizeof path[0],"fixture path length");
  file=CreateFileW(path,GENERIC_READ|GENERIC_WRITE,0,NULL,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,NULL);
  REQUIRE(file!=INVALID_HANDLE_VALUE,"create unique fixture");created=true;
  DWORD ignored=0;
  if(!DeviceIoControl(file,FSCTL_SET_SPARSE,NULL,0,NULL,0,&ignored,NULL)){
    fprintf(stderr,"BLOCKED: sparse files unavailable (Win32 %lu)\n",(unsigned long)GetLastError());rc=77;goto cleanup;
  }
  /* Do not grow an ordinary file or silently fall back to physical 4 GiB allocation. */
  FILE_ATTRIBUTE_TAG_INFO attr;
  REQUIRE(GetFileInformationByHandleEx(file,FileAttributeTagInfo,&attr,sizeof attr)&&(attr.FileAttributes&FILE_ATTRIBUTE_SPARSE_FILE)!=0,"sparse attribute missing");
  if(!position(file,LENGTH)||!SetEndOfFile(file)){
    fprintf(stderr,"BLOCKED: sparse extension not supported\n");rc=77;goto cleanup;
  }
  FILE_STANDARD_INFO allocation;
  REQUIRE(GetFileInformationByHandleEx(file,FileStandardInfo,&allocation,sizeof allocation)&&allocation.AllocationSize.QuadPart>=0&&(uint64_t)allocation.AllocationSize.QuadPart<=LIMIT,"sparse allocation exceeded 8 MiB before writes");
  for(size_t i=0;i<sizeof marks/sizeof marks[0];++i)REQUIRE(full_write(file,&marks[i]),"write sentinel");
  LARGE_INTEGER size;
  REQUIRE(GetFileSizeEx(file,&size)&&size.QuadPart==(LONGLONG)LENGTH,"fixture size not >4 GiB exactly");
  logical=(uint64_t)size.QuadPart;
  REQUIRE(FlushFileBuffers(file)&&CloseHandle(file),"close fixture");
  file=INVALID_HANDLE_VALUE;
  REQUIRE(disk_bytes(path,&physical)&&physical<=LIMIT,"sparse allocation exceeded 8 MiB after writes");
  int u=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,path,-1,utf8,sizeof utf8,NULL,NULL);
  REQUIRE(u>1,"UTF-8 fixture path");
  if(bc_device_open(&dev,&queue)!=0){bridge_error("device");goto cleanup;}
  REQUIRE(dev&&queue,"device/queue handles");
  if(bc_map_file(dev,(const uint8_t*)utf8,(size_t)u-1,&map,&got)!=0){bridge_error("real map");goto cleanup;}
  REQUIRE(map&&got==LENGTH,"bc_map_file truncated logical >4 GiB length");
  for(size_t i=0;i<sizeof marks/sizeof marks[0];++i){REQUIRE(read_equal(map,&marks[i]),"mapped sentinel differs");++reads;}
  uint8_t hole[16];memset(hole,0xff,sizeof hole);
  uint8_t zero[16]={0};
  REQUIRE(bc_buffer_read(map,GIB4+0x8000,hole,sizeof hole)==0&&memcmp(hole,zero,sizeof hole)==0,"sparse hole is not zero");
  ++reads;
  REQUIRE(bc_buffer_new(dev,64,&buf)==0&&buf,"small destination buffer");
  uint8_t data[16]={0};
  REQUIRE(bc_buffer_copy(buf,0,map,marks[1].at,16)==0&&bc_buffer_read(buf,0,data,16)==0&&memcmp(data,marks[1].bytes,16)==0,"copy spanning 4 GiB boundary");
  ++reads;
  REQUIRE(bc_buffer_copy(buf,16,map,marks[2].at,16)==0&&bc_buffer_read(buf,16,data,16)==0&&memcmp(data,marks[2].bytes,16)==0,"copy above 4 GiB");
  ++reads;
  memset(data,0xa5,sizeof data);
  REQUIRE(bc_buffer_read(map,LENGTH-4,data,sizeof data)<0,"out-of-bounds read accepted");
  for(size_t i=0;i<sizeof data;++i)REQUIRE(data[i]==0xa5,"out-of-bounds read mutated destination");
  REQUIRE(bc_buffer_read(map,LENGTH+1,data,0)<0,"out-of-bounds zero read accepted");
  REQUIRE(bc_buffer_read(map,LENGTH,data,0)==0,"valid zero-length end read rejected");
  REQUIRE(bc_buffer_copy(buf,0,map,LENGTH-4,16)<0,"out-of-bounds copy accepted");
  REQUIRE(bc_buffer_read(buf,0,data,16)==0&&memcmp(data,marks[1].bytes,16)==0,"bad copy mutated destination");
  REQUIRE(bc_buffer_write(map,marks[2].at,zero,16)<0,"write to read-only mapping accepted");
  REQUIRE(read_equal(map,&marks[2]),"mapped sentinel changed after refused write");
  REQUIRE(bc_buffer_copy(map,marks[2].at,buf,0,16)<0,"copy into read-only mapping accepted");
  REQUIRE(read_equal(map,&marks[2]),"mapped sentinel changed after refused copy");
  printf("mapping-core PASS logical_bytes=%llu physical_bytes=%llu mapped_reads=%u bounded/read-only controls=6\n",
    (unsigned long long)logical,(unsigned long long)physical,reads);
  if(strict){
    unsigned bad_paths=0;
    /* Valid path prefix followed by embedded NUL and nonempty suffix must not alias the existing file. */
    char bad[32768];REQUIRE((size_t)u+2<sizeof bad,"bad path fixture too long");
    memcpy(bad,utf8,(size_t)u);bad[u]='x';bad[u+1]='\0';
    uint64_t extra=0,extra_len=0;int32_t bad_rc=bc_map_file(dev,(const uint8_t*)bad,(size_t)u+1,&extra,&extra_len);
    if(extra)bc_release(extra);
    if(bad_rc>=0){fprintf(stderr,"FAIL: embedded NUL aliases legitimate file\n");++bad_paths;}
    /* Invalid UTF-8 is not a legal Windows model path. */
    size_t idx=0;while(idx+2<(size_t)u-1&&!( (uint8_t)utf8[idx]==0xef&&(uint8_t)utf8[idx+1]==0xbf&&(uint8_t)utf8[idx+2]==0xbd))++idx;
    REQUIRE(idx+2<(size_t)u-1,"replacement-character fixture missing");
    memcpy(bad,utf8,idx);bad[idx]=(char)0xff;memcpy(bad+idx+1,utf8+idx+3,(size_t)u-idx-3);
    extra=extra_len=0;bad_rc=bc_map_file(dev,(const uint8_t*)bad,(size_t)u-3,&extra,&extra_len);if(extra)bc_release(extra);
    if(bad_rc>=0){fprintf(stderr,"FAIL: malformed UTF-8 aliases valid replacement-character filename\n");++bad_paths;}
    REQUIRE(bad_paths==0,"strict path controls failed");puts("strict-path PASS");
  }
  rc=0;
cleanup:
  if(buf)bc_release(buf);
  if(map)bc_release(map);
  if(queue)bc_release(queue);
  if(dev)bc_release(dev);
  if(file!=INVALID_HANDLE_VALUE&&!CloseHandle(file))rc=1;
  if(created&&!clean_file(path)){fprintf(stderr,"FAIL fixture cleanup\n");rc=1;}
  if(!RemoveDirectoryW(dir)){fprintf(stderr,"FAIL directory cleanup\n");rc=1;}
  return rc;
}
