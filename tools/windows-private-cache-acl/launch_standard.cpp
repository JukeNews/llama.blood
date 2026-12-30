// Launch the exact synthetic ACL probe with a safe existing lower-privilege
// CI-runner token. No new accounts, passwords, policy changes or real cache.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include <exception>

namespace {
struct Failure final:std::runtime_error{explicit Failure(const char* m):std::runtime_error(m){}};
void req(bool v,const char* m){if(!v)throw Failure(m);}
struct Handle{
 HANDLE h=INVALID_HANDLE_VALUE;
 Handle()=default;explicit Handle(HANDLE v):h(v){}
 Handle(const Handle&)=delete;Handle& operator=(const Handle&)=delete;
 Handle(Handle&& a)noexcept:h(a.h){a.h=INVALID_HANDLE_VALUE;}
 Handle& operator=(Handle&& a)noexcept{if(this!=&a){close();h=a.h;a.h=INVALID_HANDLE_VALUE;}return *this;}
 bool ok()const{return h!=INVALID_HANDLE_VALUE&&h!=nullptr;}
 void close(){if(ok())CloseHandle(h);h=INVALID_HANDLE_VALUE;}~Handle(){close();}
};
std::vector<unsigned char> token_info(HANDLE h,TOKEN_INFORMATION_CLASS c) {
 DWORD n=0;GetTokenInformation(h,c,nullptr,0,&n);req(n>0&&n<65536,"token metadata unavailable");
 std::vector<unsigned char>b(n);req(GetTokenInformation(h,c,b.data(),n,&n)!=FALSE,"token metadata read failed");return b;
}
std::wstring var(const wchar_t* n){
 DWORD l=GetEnvironmentVariableW(n,nullptr,0);req(l>1&&l<32768,"missing trusted runner environment");
 std::wstring b(l,L'\0');DWORD k=GetEnvironmentVariableW(n,&b[0],l);
 req(k>0&&k<l,"invalid trusted runner environment");b.resize(k);return b;
}
std::wstring append(const std::wstring& a,const std::wstring& b){return a+L"\\"+b;}
bool same(const std::wstring& a,const std::wstring& b){return CompareStringOrdinal(a.c_str(),-1,b.c_str(),-1,TRUE)==CSTR_EQUAL;}
std::vector<unsigned char> wellknown(WELL_KNOWN_SID_TYPE t) {
 std::vector<unsigned char> b(SECURITY_MAX_SID_SIZE);DWORD n=static_cast<DWORD>(b.size());
 req(CreateWellKnownSid(t,nullptr,b.data(),&n)!=FALSE,"well-known SID unavailable");return b;
}
struct State {bool elevated=false,admin=false,restricted=false,same_user=false;DWORD integrity=0;};
State state(HANDLE h,PSID parent) {
 State s;
 auto u=token_info(h,TokenUser);auto* sid=reinterpret_cast<TOKEN_USER*>(u.data())->User.Sid;
 s.same_user=IsValidSid(sid)&&EqualSid(sid,parent);
 auto e=token_info(h,TokenElevation);s.elevated=reinterpret_cast<TOKEN_ELEVATION*>(e.data())->TokenIsElevated!=0;
 auto il=token_info(h,TokenIntegrityLevel);PSID l=reinterpret_cast<TOKEN_MANDATORY_LABEL*>(il.data())->Label.Sid;
 req(IsValidSid(l)!=FALSE,"integrity SID invalid");PUCHAR k=GetSidSubAuthorityCount(l);req(k&&*k>0,"integrity SID count");
 s.integrity=*GetSidSubAuthority(l,static_cast<DWORD>(*k-1));s.restricted=IsTokenRestricted(h)!=FALSE;
 auto admins=wellknown(WinBuiltinAdministratorsSid);HANDLE imp=nullptr;
 req(DuplicateTokenEx(h,TOKEN_QUERY,nullptr,SecurityIdentification,TokenImpersonation,&imp)!=FALSE,"membership inspection token unavailable");
 Handle mi(imp);BOOL a=FALSE;req(CheckTokenMembership(mi.h,admins.data(),&a)!=FALSE,"administrator membership inspection failed");
 s.admin=a!=FALSE;return s;
}
bool eligible(const State& s){return s.same_user&&!s.elevated&&!s.admin&&s.integrity>=SECURITY_MANDATORY_MEDIUM_RID&&s.integrity<SECURITY_MANDATORY_HIGH_RID;}
Handle linked_token(HANDLE parent,PSID sid) {
 TOKEN_LINKED_TOKEN linked{};DWORD got=0;
 if(!GetTokenInformation(parent,TokenLinkedToken,&linked,static_cast<DWORD>(sizeof(linked)),&got))return Handle();
 Handle source(linked.LinkedToken);if(!source.ok())return Handle();
 HANDLE h=nullptr;
 if(!DuplicateTokenEx(source.h,TOKEN_QUERY|TOKEN_DUPLICATE|TOKEN_ASSIGN_PRIMARY|TOKEN_ADJUST_DEFAULT,nullptr,
                     SecurityImpersonation,TokenPrimary,&h))return Handle();
 Handle token(h);
 if(!eligible(state(token.h,sid)))return Handle();
 return token;
}
Handle restricted_token(HANDLE parent,PSID user) {
 auto admins=wellknown(WinBuiltinAdministratorsSid);
 SID_AND_ATTRIBUTES disable{admins.data(),0};
 HANDLE h=nullptr;
 if(!CreateRestrictedToken(parent,DISABLE_MAX_PRIVILEGE|LUA_TOKEN,1,&disable,0,nullptr,0,nullptr,&h)) {
  if(!CreateRestrictedToken(parent,DISABLE_MAX_PRIVILEGE,1,&disable,0,nullptr,0,nullptr,&h))return Handle();
 }
 Handle restricted(h);
 State st=state(h,user);
 if(st.integrity>=SECURITY_MANDATORY_HIGH_RID){
  auto medium=wellknown(WinMediumLabelSid);
  DWORD ns=GetLengthSid(medium.data());std::vector<unsigned char> raw(sizeof(TOKEN_MANDATORY_LABEL)+ns,0);
  auto* label=reinterpret_cast<TOKEN_MANDATORY_LABEL*>(raw.data());void* dest=raw.data()+sizeof(TOKEN_MANDATORY_LABEL);
  req(CopySid(ns,dest,medium.data())!=FALSE,"medium SID copy failed");
  label->Label.Sid=dest;label->Label.Attributes=SE_GROUP_INTEGRITY;
  if(!SetTokenInformation(h,TokenIntegrityLevel,label,static_cast<DWORD>(raw.size())))return Handle();
 }
 if(!eligible(state(h,user)))return Handle();
 return restricted;
}
struct Attr {
 std::vector<unsigned char> raw;
 PPROC_THREAD_ATTRIBUTE_LIST p=nullptr;
 explicit Attr(HANDLE* list,SIZE_T size){
  SIZE_T n=0;InitializeProcThreadAttributeList(nullptr,1,0,&n);req(n>0&&n<65536,"attribute list size");
  raw.resize(n);p=reinterpret_cast<PPROC_THREAD_ATTRIBUTE_LIST>(raw.data());
  req(InitializeProcThreadAttributeList(p,1,0,&n)!=FALSE,"attribute list setup failed");
  if(!UpdateProcThreadAttribute(p,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,list,size,nullptr,nullptr)){
   DeleteProcThreadAttributeList(p);p=nullptr;throw Failure("restricted child handle allowlist failed");
  }
 }
 ~Attr(){if(p)DeleteProcThreadAttributeList(p);}
};
std::wstring child_env(const std::wstring& temp){
 std::vector<std::wstring> v={L"GITHUB_ACTIONS=true",L"RUNNER_TEMP="+temp,
  L"SystemRoot="+var(L"SystemRoot"),L"WINDIR="+var(L"WINDIR"),L"Path="+var(L"SystemRoot")+L"\\System32;"+var(L"SystemRoot"),L"TEMP="+temp,L"TMP="+temp};
 std::sort(v.begin(),v.end(),[](const auto& a,const auto& b){return CompareStringOrdinal(a.c_str(),-1,b.c_str(),-1,TRUE)==CSTR_LESS_THAN;});
 std::wstring s;for(const auto& x:v){s+=x;s.push_back(L'\0');}s.push_back(L'\0');return s;
}
struct Child {
 Handle process,thread;
 bool complete=false;
 ~Child(){if(process.ok()&&!complete){TerminateProcess(process.h,1);WaitForSingleObject(process.h,4000);}}
};
bool launch(HANDLE token,const std::wstring& exe,const std::wstring& temp,Handle& log,Handle& nul,Child& child) {
 HANDLE hs[2]={log.h,nul.h};Attr attr(hs,sizeof(hs));
 STARTUPINFOEXW si{};si.StartupInfo.cb=static_cast<DWORD>(sizeof(si));si.lpAttributeList=attr.p;
 si.StartupInfo.dwFlags=STARTF_USESTDHANDLES;si.StartupInfo.hStdInput=nul.h;si.StartupInfo.hStdOutput=log.h;si.StartupInfo.hStdError=log.h;
 PROCESS_INFORMATION pi{};
 std::wstring cmd=L"\""+exe+L"\"",env=child_env(temp);
 if(!CreateProcessAsUserW(token,exe.c_str(),&cmd[0],nullptr,nullptr,TRUE,
     CREATE_SUSPENDED|EXTENDED_STARTUPINFO_PRESENT|CREATE_UNICODE_ENVIRONMENT|CREATE_NO_WINDOW,
     &env[0],temp.c_str(),&si.StartupInfo,&pi))return false;
 child.process=Handle(pi.hProcess);child.thread=Handle(pi.hThread);return true;
}
std::string logs(HANDLE h) {
 LARGE_INTEGER z{};req(SetFilePointerEx(h,z,nullptr,FILE_BEGIN)!=FALSE,"child log seek failed");
 std::vector<char>b(32768);DWORD n=0;
 req(ReadFile(h,b.data(),static_cast<DWORD>(b.size()),&n,nullptr)!=FALSE&&n<b.size(),"child log missing/oversized");
 return std::string(b.data(),n);
}
void verify_child_image(HANDLE process,const std::wstring& wanted){
 DWORD n=32768;std::wstring name(n,L'\0');req(QueryFullProcessImageNameW(process,0,&name[0],&n)!=FALSE,"child image query failed");
 name.resize(n);req(same(name,wanted),"unexpected child executable");
}
size_t matches(const std::string& a,const std::string& x){size_t pos=0,n=0;while((pos=a.find(x,pos))!=std::string::npos){++n;pos+=x.size();}return n;}
}
int wmain(){
 try{
  req(var(L"GITHUB_ACTIONS")==L"true","isolated GitHub Actions only");
  SetErrorMode(SEM_FAILCRITICALERRORS|SEM_NOGPFAULTERRORBOX|SEM_NOOPENFILEERRORBOX);
  std::wstring temp=var(L"RUNNER_TEMP");
  req(temp.size()>3&&temp[1]==L':'&&temp[2]==L'\\',"not a local runner temp");
  std::wstring own(32768,L'\0');DWORD n=GetModuleFileNameW(nullptr,&own[0],static_cast<DWORD>(own.size()));req(n>0&&n<own.size(),"launcher path unavailable");own.resize(n);
  auto idx=own.find_last_of(L'\\');req(idx!=std::wstring::npos,"launcher directory missing");
  std::wstring dir=own.substr(0,idx),expected=temp+L"\\";
  req(dir.size()>expected.size()&&CompareStringOrdinal(dir.c_str(),static_cast<int>(expected.size()),expected.c_str(),static_cast<int>(expected.size()),TRUE)==CSTR_EQUAL,"launcher is outside disposable runner scratch");
  std::wstring exe=append(dir,L"acl-probe.exe");
  DWORD attrs=GetFileAttributesW(exe.c_str());req(attrs!=INVALID_FILE_ATTRIBUTES&&(attrs&(FILE_ATTRIBUTE_REPARSE_POINT|FILE_ATTRIBUTE_DIRECTORY))==0,"exact probe executable missing");
  HANDLE p=nullptr;req(OpenProcessToken(GetCurrentProcess(),TOKEN_QUERY|TOKEN_DUPLICATE|TOKEN_ASSIGN_PRIMARY|TOKEN_ADJUST_DEFAULT,&p)!=FALSE,"runner token unavailable");Handle parent(p);
  auto user=token_info(p,TokenUser);PSID sid=reinterpret_cast<TOKEN_USER*>(user.data())->User.Sid;
  req(IsValidSid(sid)!=FALSE,"invalid parent SID");
  SECURITY_ATTRIBUTES inheritable{};inheritable.nLength=static_cast<DWORD>(sizeof(inheritable));inheritable.bInheritHandle=TRUE;
  const std::wstring log_path=append(dir,L"standard-token.log");
  Handle log(CreateFileW(log_path.c_str(),GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_DELETE,&inheritable,
                         CREATE_NEW,FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE,nullptr));
  Handle nul(CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&inheritable,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr));
  req(log.ok()&&nul.ok(),"synthetic child log handles unavailable");
  Child child;const char* route="existing-linked-token";
  Handle lower=linked_token(p,sid);
  bool made=lower.ok()&&launch(lower.h,exe,temp,log,nul,child);
  if(!made){route="same-user-restricted-token";lower=restricted_token(p,sid);made=lower.ok()&&launch(lower.h,exe,temp,log,nul,child);}
  req(made,"no safe existing lower token could launch the synthetic probe; no escalation or account fallback");
  verify_child_image(child.process.h,exe);
  HANDLE ct=nullptr;req(OpenProcessToken(child.process.h,TOKEN_QUERY|TOKEN_DUPLICATE,&ct)!=FALSE,"actual suspended child token unavailable");
  Handle observed(ct);State s=state(ct,sid);req(eligible(s),"actual child not non-elevated medium-integrity same-user non-admin");
  std::printf("ACL_CHILD_OBSERVED {\"route\":\"%s\",\"same_user\":true,\"elevated\":false,\"admin_enabled\":false,\"integrity_rid\":%lu,\"restricted\":%s}\n",route,static_cast<unsigned long>(s.integrity),s.restricted?"true":"false");std::fflush(stdout);
  req(ResumeThread(child.thread.h)==1,"child did not resume from single initial suspend");
  req(WaitForSingleObject(child.process.h,120000)==WAIT_OBJECT_0,"bounded child execution failed");
  child.complete=true;DWORD rc=1;req(GetExitCodeProcess(child.process.h,&rc)!=FALSE,"child exit unavailable");
  req(FlushFileBuffers(log.h)!=FALSE,"synthetic child log flush failed");
  const std::string output=logs(log.h);
  std::printf("ACL_CHILD_EXIT {\"exit_decimal\":%lu,\"exit_hex\":\"%08lX\",\"output_bytes\":%zu}\n",static_cast<unsigned long>(rc),static_cast<unsigned long>(rc),output.size());std::fflush(stdout);
  std::fwrite(output.data(),1,output.size(),stdout);std::fflush(stdout);
  req(rc==0&&matches(output,"ACL_PROBE_CASE ")==12&&matches(output," PASS")==12&&
      output.find("\"cases_passed\":12")!=std::string::npos&&output.find("\"runner_token_elevated\":false")!=std::string::npos,
      "exact non-elevated child ACL gate not complete");
  std::printf("ACL_STANDARD_TOKEN_RESULT {\"route\":\"%s\",\"actual_child_non_elevated\":true,\"actual_child_admin_enabled\":false,\"actual_child_integrity_rid\":%lu,\"actual_child_restricted\":%s,\"same_runner_user\":true,\"child_cases_passed\":12,\"same_compiled_probe\":true,\"alternate_account_created\":false,\"server_guard_changed\":false}\n",
    route,static_cast<unsigned long>(s.integrity),s.restricted?"true":"false");
  return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"ACL_STANDARD_TOKEN_HOLD %s\n",e.what());return 2;}
}

