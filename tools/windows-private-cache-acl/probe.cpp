// Isolated Windows cache ACL prototype. Never opens a real cache or model.
// MIT, existing llama.blood repository license applies. Not server integration.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <aclapi.h>
#include <winioctl.h>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <string>
#include <vector>
#include <stdexcept>
#include <exception>
#include <utility>
#include <cstddef>
#include <cstdint>

namespace {
struct Failure final : std::runtime_error { explicit Failure(const char* what) : std::runtime_error(what) {} };
void require(bool v,const char* msg) { if(!v) throw Failure(msg); }
struct Handle {
    HANDLE v = INVALID_HANDLE_VALUE;
    Handle()=default; explicit Handle(HANDLE h):v(h){}
    Handle(Handle&& o) noexcept:v(o.v){o.v=INVALID_HANDLE_VALUE;}
    Handle& operator=(Handle&& o) noexcept { if(this!=&o){close();v=o.v;o.v=INVALID_HANDLE_VALUE;}return *this;}
    Handle(const Handle&)=delete; Handle& operator=(const Handle&)=delete;
    ~Handle(){close();}
    bool ok()const{return v!=INVALID_HANDLE_VALUE && v!=nullptr;}
    void close(){if(ok())CloseHandle(v);v=INVALID_HANDLE_VALUE;}
};
struct Local {
    HLOCAL p=nullptr;
    ~Local(){if(p)LocalFree(p);}
};
std::wstring env(const wchar_t* name) {
    DWORD n=GetEnvironmentVariableW(name,nullptr,0);
    require(n>1&&n<32768,"missing/oversized CI environment");
    std::wstring s(n,L'\0');DWORD got=GetEnvironmentVariableW(name,&s[0],n);
    require(got>0&&got<n,"bad CI environment");s.resize(got);return s;
}
bool same_path(const std::wstring& a,const std::wstring& b) {
    return CompareStringOrdinal(a.c_str(),-1,b.c_str(),-1,TRUE)==CSTR_EQUAL;
}
std::wstring append(const std::wstring& a,const std::wstring& b){return a+L"\\"+b;}
std::wstring full_path(HANDLE h) {
    constexpr DWORD cap=32768;
    std::wstring p(cap,L'\0');
    DWORD n=GetFinalPathNameByHandleW(h,&p[0],cap,FILE_NAME_NORMALIZED|VOLUME_NAME_DOS);
    require(n>0&&n<cap,"canonical handle path unavailable");p.resize(n);
    return p;
}
bool local_dos_path(const std::wstring& p) {
    return p.size()>3&&((p[0]>=L'A'&&p[0]<=L'Z')||(p[0]>=L'a'&&p[0]<=L'z'))&&p[1]==L':'&&p[2]==L'\\'
        &&p.find(L'/')==std::wstring::npos && p.find(L':',2)==std::wstring::npos;
}
bool safe_component(const std::wstring& s) {
    if(s.empty()||s.size()>64||s.back()==L'.')return false;
    for(wchar_t c:s)if(!(c>=L'a'&&c<=L'z')&&!(c>=L'A'&&c<=L'Z')&&!(c>=L'0'&&c<=L'9')&&c!=L'-'&&c!=L'_'&&c!=L'.')return false;
    if(s==L"."||s==L"..")return false;
    const auto dot=s.find(L'.');std::wstring stem=s.substr(0,dot);
    for(auto& c:stem)c=static_cast<wchar_t>(std::towupper(c));
    if(stem==L"CON"||stem==L"PRN"||stem==L"AUX"||stem==L"NUL")return false;
    if(stem.size()==4&&(stem.compare(0,3,L"COM")==0||stem.compare(0,3,L"LPT")==0)&&stem[3]>=L'1'&&stem[3]<=L'9')return false;
    return true;
}
std::vector<unsigned char> token_info(HANDLE t,TOKEN_INFORMATION_CLASS k) {
    DWORD n=0;GetTokenInformation(t,k,nullptr,0,&n);
    require(n>0&&n<65536,"token info size");
    std::vector<unsigned char>b(n);require(GetTokenInformation(t,k,b.data(),n,&n)!=FALSE,"token information unavailable");return b;
}
struct Token {
    Handle handle;
    std::vector<unsigned char> owner_bytes;
    PSID sid=nullptr;
    bool elevated=false;
    Token(){
        HANDLE h=nullptr;require(OpenProcessToken(GetCurrentProcess(),TOKEN_QUERY|TOKEN_DUPLICATE|TOKEN_IMPERSONATE,&h)!=FALSE,"process token unavailable");
        handle=Handle(h);owner_bytes=token_info(h,TokenUser);
        sid=reinterpret_cast<TOKEN_USER*>(owner_bytes.data())->User.Sid;
        require(IsValidSid(sid)!=FALSE,"invalid user SID");
        auto e=token_info(h,TokenElevation);elevated=reinterpret_cast<TOKEN_ELEVATION*>(e.data())->TokenIsElevated!=0;
    }
};
enum class Policy { Private, Broad, Deny, Unprotected };
struct Descriptor {
    SECURITY_DESCRIPTOR sd{};
    std::vector<unsigned char> storage;
    SECURITY_ATTRIBUTES sa{};
    Descriptor(PSID owner,PSID world,bool dir,Policy policy):storage(512) {
        auto* acl=reinterpret_cast<PACL>(storage.data());
        require(InitializeAcl(acl,static_cast<DWORD>(storage.size()),ACL_REVISION)!=FALSE,"ACL initialization failed");
        const DWORD flags=dir?(OBJECT_INHERIT_ACE|CONTAINER_INHERIT_ACE):0;
        if(policy==Policy::Deny) require(AddAccessDeniedAceEx(acl,ACL_REVISION,flags,FILE_READ_DATA,owner)!=FALSE,"deny ACE creation failed");
        require(AddAccessAllowedAceEx(acl,ACL_REVISION,flags,FILE_ALL_ACCESS,owner)!=FALSE,"owner ACE creation failed");
        if(policy==Policy::Broad)require(AddAccessAllowedAceEx(acl,ACL_REVISION,flags,FILE_GENERIC_READ,world)!=FALSE,"broad ACE creation failed");
        require(InitializeSecurityDescriptor(&sd,SECURITY_DESCRIPTOR_REVISION)!=FALSE,"descriptor initialization failed");
        require(SetSecurityDescriptorOwner(&sd,owner,FALSE)!=FALSE,"descriptor owner failed");
        require(SetSecurityDescriptorDacl(&sd,TRUE,acl,FALSE)!=FALSE,"descriptor DACL failed");
        if(policy!=Policy::Unprotected)require(SetSecurityDescriptorControl(&sd,SE_DACL_PROTECTED,SE_DACL_PROTECTED)!=FALSE,"private ACL protection failed");
        sa.nLength=static_cast<DWORD>(sizeof(sa));sa.lpSecurityDescriptor=&sd;sa.bInheritHandle=FALSE;
    }
};
enum class Why { Good, Open, Owner, Dacl, Reparse, Hardlink, Type, Volume, Path, Query };
Why descriptor_check(PSECURITY_DESCRIPTOR sd,PSID owner,bool directory) {
    if(!sd||!IsValidSecurityDescriptor(sd))return Why::Dacl;
    PSID actual=nullptr;BOOL defaulted=FALSE;
    if(!GetSecurityDescriptorOwner(sd,&actual,&defaulted)||!actual||!IsValidSid(actual)||!EqualSid(actual,owner))return Why::Owner;
    SECURITY_DESCRIPTOR_CONTROL ctrl{};DWORD rev=0;
    if(!GetSecurityDescriptorControl(sd,&ctrl,&rev)||(ctrl&SE_DACL_PRESENT)==0||(ctrl&SE_DACL_PROTECTED)==0)return Why::Dacl;
    BOOL present=FALSE;PACL acl=nullptr;
    if(!GetSecurityDescriptorDacl(sd,&present,&acl,&defaulted)||!present||!acl||!IsValidAcl(acl)||acl->AceCount!=1)return Why::Dacl;
    void* ptr=nullptr;if(!GetAce(acl,0,&ptr)||!ptr)return Why::Dacl;
    const auto* hdr=static_cast<const ACE_HEADER*>(ptr);
    const BYTE want=directory?static_cast<BYTE>(OBJECT_INHERIT_ACE|CONTAINER_INHERIT_ACE):0;
    if(hdr->AceType!=ACCESS_ALLOWED_ACE_TYPE||hdr->AceFlags!=want||
       static_cast<size_t>(hdr->AceSize)<offsetof(ACCESS_ALLOWED_ACE,SidStart)+8)return Why::Dacl;
    const auto* ace=static_cast<const ACCESS_ALLOWED_ACE*>(ptr);
    PSID sid=const_cast<DWORD*>(&ace->SidStart);
    if(!IsValidSid(sid)||static_cast<size_t>(hdr->AceSize)<offsetof(ACCESS_ALLOWED_ACE,SidStart)+GetLengthSid(sid)||
       ace->Mask!=FILE_ALL_ACCESS||!EqualSid(sid,owner))return Why::Dacl;
    return Why::Good;
}
Why inspect_handle(HANDLE h,PSID owner,bool directory,const std::wstring& expected) {
    if(h==INVALID_HANDLE_VALUE||h==nullptr)return Why::Open;
    if(GetFileType(h)!=FILE_TYPE_DISK)return Why::Type;
    BY_HANDLE_FILE_INFORMATION i{};
    if(!GetFileInformationByHandle(h,&i))return Why::Query;
    if((i.dwFileAttributes&FILE_ATTRIBUTE_REPARSE_POINT)!=0)return Why::Reparse;
    if(((i.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY)!=0)!=directory)return Why::Type;
    if(!directory&&i.nNumberOfLinks!=1)return Why::Hardlink;
    DWORD flags=0;
    if(!GetVolumeInformationByHandleW(h,nullptr,0,nullptr,nullptr,&flags,nullptr,0)||
       (flags&FILE_PERSISTENT_ACLS)==0)return Why::Volume;
    std::wstring canon=full_path(h);
    if(canon.rfind(L"\\\\?\\",0)!=0||!local_dos_path(canon.substr(4)))return Why::Path;
    if(!expected.empty()&&!same_path(canon,expected))return Why::Path;
    PSID owns=nullptr;PACL acl=nullptr;PSECURITY_DESCRIPTOR sd=nullptr;
    DWORD rc=GetSecurityInfo(h,SE_FILE_OBJECT,OWNER_SECURITY_INFORMATION|DACL_SECURITY_INFORMATION,&owns,nullptr,&acl,nullptr,&sd);
    Local mem{static_cast<HLOCAL>(sd)};
    if(rc!=ERROR_SUCCESS||!sd)return Why::Query;
    return descriptor_check(sd,owner,directory);
}
Handle open_checked_handle(const std::wstring& path,bool data) {
    const DWORD access=READ_CONTROL|FILE_READ_ATTRIBUTES|(data?GENERIC_READ:0);
    const DWORD share=data?FILE_SHARE_READ:(FILE_SHARE_READ|FILE_SHARE_WRITE);
    return Handle(CreateFileW(path.c_str(),access,share,nullptr,OPEN_EXISTING,
                      FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
}
struct Fixture {
    std::wstring root;
    struct Entry{std::wstring path;bool directory;};
    std::vector<Entry> entries;
    bool cleaned=false;
    ~Fixture(){if(!cleaned)cleanup();}
    void note(const std::wstring& p,bool dir){entries.push_back({p,dir});}
    void directory(const std::wstring& p,Descriptor& sd) {
        require(CreateDirectoryW(p.c_str(),&sd.sa)!=FALSE,"synthetic directory creation failed");
        note(p,true);
    }
    void file(const std::wstring& p,Descriptor& sd,bool data) {
        const DWORD access=data?(GENERIC_READ|GENERIC_WRITE):(READ_CONTROL|WRITE_DAC|FILE_WRITE_ATTRIBUTES);
        Handle f(CreateFileW(p.c_str(),access,FILE_SHARE_READ,&sd.sa,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr));
        require(f.ok(),"synthetic file creation failed");
        note(p,false);
        if(data){const char marker[]="synthetic-marker-only";DWORD done=0;
            require(WriteFile(f.v,marker,static_cast<DWORD>(sizeof(marker)-1),&done,nullptr)!=FALSE&&done==static_cast<DWORD>(sizeof(marker)-1),"synthetic marker write failed");}
    }
    bool cleanup(){
        bool ok=true;
        for(auto i=entries.rbegin();i!=entries.rend();++i){
            BOOL d=i->directory?RemoveDirectoryW(i->path.c_str()):DeleteFileW(i->path.c_str());
            if(!d){const DWORD e=GetLastError();if(e!=ERROR_FILE_NOT_FOUND&&e!=ERROR_PATH_NOT_FOUND)ok=false;}
        }
        cleaned=true;
        return ok&&GetFileAttributesW(root.c_str())==INVALID_FILE_ATTRIBUTES;
    }
};
struct BoundPath {
    std::vector<Handle> chain;
    Why why=Why::Query;
    HANDLE leaf()const{return chain.empty()?INVALID_HANDLE_VALUE:chain.back().v;}
};
BoundPath verify_under(const std::wstring& root,PSID owner,const std::vector<std::wstring>& parts,bool file,bool data=false) {
    BoundPath out;
    // Open and hold every directory without FILE_SHARE_DELETE so a verified component
    // cannot be renamed out from under this read. No path reopening after verifying leaf.
    auto h=open_checked_handle(root,false);
    if(!h.ok()){out.why=Why::Open;return out;}
    out.why=inspect_handle(h.v,owner,true,L"\\\\?\\"+root);
    if(out.why!=Why::Good)return out;
    const std::wstring canonical=full_path(h.v);
    out.chain.push_back(std::move(h));
    std::wstring path=root, expected=canonical;
    for(size_t i=0;i<parts.size();++i){
        if(!safe_component(parts[i])){out.why=Why::Path;return out;}
        path=append(path,parts[i]);expected=append(expected,parts[i]);
        bool is_dir=i+1<parts.size()||!file;
        auto child=open_checked_handle(path,!is_dir&&data);
        if(!child.ok()){out.why=Why::Open;return out;}
        out.why=inspect_handle(child.v,owner,is_dir,expected);
        if(out.why!=Why::Good)return out;
        out.chain.push_back(std::move(child));
    }
    out.why=Why::Good;return out;
}
void marker_read(HANDLE h) {
    char b[32]{};DWORD n=0;LARGE_INTEGER zero{};
    require(SetFilePointerEx(h,zero,nullptr,FILE_BEGIN)!=FALSE,"marker seek failed");
    require(ReadFile(h,b,static_cast<DWORD>(sizeof b),&n,nullptr)!=FALSE&&n==21&&std::memcmp(b,"synthetic-marker-only",21)==0,"same verified handle read failed");
}
void set_mountpoint(const std::wstring& link,const std::wstring& target) {
    auto h=Handle(CreateFileW(link.c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,
                             FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
    require(h.ok(),"synthetic junction open failed");
    const std::wstring sub=L"\\??\\"+target;
    const size_t a=sub.size()*sizeof(wchar_t), b=target.size()*sizeof(wchar_t);
    require(a+b+20<65535,"synthetic junction path too long");
    std::vector<unsigned char> payload(16+a+2+b+2,0);
    auto w32=[&](size_t at,DWORD v){std::memcpy(payload.data()+at,&v,4);};
    auto w16=[&](size_t at,WORD v){std::memcpy(payload.data()+at,&v,2);};
    w32(0,IO_REPARSE_TAG_MOUNT_POINT);w16(4,static_cast<WORD>(payload.size()-8));
    w16(8,0);w16(10,static_cast<WORD>(a));w16(12,static_cast<WORD>(a+2));w16(14,static_cast<WORD>(b));
    std::memcpy(payload.data()+16,sub.data(),a);
    std::memcpy(payload.data()+16+a+2,target.data(),b);
    DWORD returned=0;
    require(DeviceIoControl(h.v,FSCTL_SET_REPARSE_POINT,payload.data(),static_cast<DWORD>(payload.size()),nullptr,0,&returned,nullptr)!=FALSE,
            "actual synthetic NTFS junction creation failed");
}
struct Impersonation {
    bool active=false;
    explicit Impersonation(HANDLE h){require(ImpersonateLoggedOnUser(h)!=FALSE,"restricted synthetic token impersonation failed");active=true;}
    void revert(){if(active){if(!RevertToSelf())std::terminate();active=false;}}
    ~Impersonation(){revert();}
};
size_t passed=0;
void pass(const char* name){++passed;std::printf("ACL_PROBE_CASE %s PASS\n",name);std::fflush(stdout);}
}
int wmain() {
    try {
        require(env(L"GITHUB_ACTIONS")==L"true","only isolated GitHub Actions execution allowed");
        const std::wstring temp=env(L"RUNNER_TEMP");
        require(local_dos_path(temp),"runner scratch is not an absolute local DOS path");
        Token token;
        unsigned char world_buf[SECURITY_MAX_SID_SIZE]{};DWORD world_size=static_cast<DWORD>(sizeof(world_buf));
        require(CreateWellKnownSid(WinWorldSid,nullptr,world_buf,&world_size)!=FALSE,"world SID fixture failed");
        PSID world=world_buf;
        Descriptor owner_dir(token.sid,world,true,Policy::Private);
        Descriptor owner_file(token.sid,world,false,Policy::Private);
        Descriptor broad(token.sid,world,false,Policy::Broad);
        Descriptor deny(token.sid,world,false,Policy::Deny);
        Descriptor inherit(token.sid,world,false,Policy::Unprotected);
        Fixture f;
        f.root=append(temp,L"private-cache-acl-probe-"+std::to_wstring(GetCurrentProcessId()));
        require(GetFileAttributesW(f.root.c_str())==INVALID_FILE_ATTRIBUTES&&GetLastError()==ERROR_FILE_NOT_FOUND,"choose genuinely fresh root");
        f.directory(f.root,owner_dir);
        const std::wstring shard=append(f.root,L"shard");
        f.directory(shard,owner_dir);
        const std::wstring marker=append(shard,L"block.kv");
        f.file(marker,owner_file,true);
        {
            auto v=verify_under(f.root,token.sid,{L"shard",L"block.kv"},true,true);
            require(v.why==Why::Good,"owner-only protected ACL path failed");
            marker_read(v.leaf());
            pass("private-containment-and-read-through-verified-handle");
            require(inspect_handle(v.leaf(),world,false,L"")==Why::Owner,"wrong expected owner was accepted");
            pass("actual-handle-wrong-owner-expectation-rejected");
            std::wstring moved=append(shard,L"rename-attempt.kv");
            BOOL renamed=MoveFileExW(marker.c_str(),moved.c_str(),0);
            if(renamed) f.note(moved,false);
            require(!renamed&&GetLastError()==ERROR_SHARING_VIOLATION,"verified leaf was not locked against rename");
            pass("open-verified-handle-blocks-leaf-rename");
        }
        const auto a=append(shard,L"broad.kv");f.file(a,broad,false);
        {auto v=verify_under(f.root,token.sid,{L"shard",L"broad.kv"},true);require(v.why==Why::Dacl,"broad grant not rejected");}
        pass("actual-extra-broad-readable-ACE-rejected");
        const auto d=append(shard,L"deny.kv");f.file(d,deny,false);
        {auto v=verify_under(f.root,token.sid,{L"shard",L"deny.kv"},true);require(v.why==Why::Dacl,"deny ACE not rejected");}
        {auto h=open_checked_handle(d,true);require(!h.ok()&&GetLastError()==ERROR_ACCESS_DENIED,"synthetic deny did not deny actual data read");}
        pass("actual-deny-ACL-and-read-denial");
        const auto ih=append(shard,L"inherit.kv");f.file(ih,inherit,false);
        {auto v=verify_under(f.root,token.sid,{L"shard",L"inherit.kv"},true);require(v.why==Why::Dacl,"unprotected/inheriting file not rejected");}
        pass("actual-unprotected-inheritance-rejected");
        {
            SECURITY_DESCRIPTOR sd{};
            require(InitializeSecurityDescriptor(&sd,SECURITY_DESCRIPTOR_REVISION)!=FALSE&&
                    SetSecurityDescriptorOwner(&sd,token.sid,FALSE)!=FALSE&&
                    SetSecurityDescriptorDacl(&sd,TRUE,nullptr,FALSE)!=FALSE&&
                    SetSecurityDescriptorControl(&sd,SE_DACL_PROTECTED,SE_DACL_PROTECTED)!=FALSE,"synthetic null descriptor construction failed");
            require(descriptor_check(&sd,token.sid,false)==Why::Dacl,"NULL DACL accepted");
            pass("in-memory-null-DACL-rejected-without-creating-public-file");
        }
        const std::wstring alias=append(shard,L"alias.kv");
        require(CreateHardLinkW(alias.c_str(),marker.c_str(),nullptr)!=FALSE,"synthetic hardlink creation failed");f.note(alias,false);
        {auto v=verify_under(f.root,token.sid,{L"shard",L"block.kv"},true);require(v.why==Why::Hardlink,"multiple names not rejected");
         auto w=verify_under(f.root,token.sid,{L"shard",L"alias.kv"},true);require(w.why==Why::Hardlink,"alias not rejected");}
        require(DeleteFileW(alias.c_str())!=FALSE,"synthetic hardlink cleanup failed");
        pass("actual-hardlink-both-names-rejected-and-cleaned");
        const std::wstring junction=append(f.root,L"junction");
        f.directory(junction,owner_dir);set_mountpoint(junction,shard);
        {auto v=verify_under(f.root,token.sid,{L"junction"},false);require(v.why==Why::Reparse,"junction leaf not rejected");
         auto w=verify_under(f.root,token.sid,{L"junction",L"block.kv"},true);require(w.why==Why::Reparse,"junction parent not rejected");}
        require(RemoveDirectoryW(junction.c_str())!=FALSE,"synthetic junction cleanup failed");
        {auto v=verify_under(f.root,token.sid,{L"shard",L"block.kv"},true,true);require(v.why==Why::Good,"junction cleanup affected target");marker_read(v.leaf());}
        pass("actual-intermediate-and-final-NTFS-junction-rejected-target-preserved");
        for(const auto& component:std::vector<std::wstring>{L"..",L".",L"a\\b",L"a:stream",L"CON",L"trailing."}){
            auto v=verify_under(f.root,token.sid,{component},true);require(v.why==Why::Path,"relative name escape accepted");}
        pass("unsafe-component-rejected");
        // A restricted token of the same account gives an OS-enforced second access check
        // with World as its restricting SID; no new account, credentials or SID grants.
        SID_AND_ATTRIBUTES restricting{world,0};HANDLE restricted=nullptr;
        require(CreateRestrictedToken(token.handle.v,DISABLE_MAX_PRIVILEGE,0,nullptr,0,nullptr,1,&restricting,&restricted)!=FALSE,
                "restricted-token creation failed");
        Handle restricted_h(restricted);
        {
            Impersonation imp(restricted_h.v);
            Handle denied=Handle(CreateFileW(marker.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
            DWORD reason=GetLastError();
            imp.revert();
            require(!denied.ok()&&reason==ERROR_ACCESS_DENIED,"restricted synthetic token could read private data");
        }
        {auto v=verify_under(f.root,token.sid,{L"shard",L"block.kv"},true,true);require(v.why==Why::Good,"owner lost access after revert");marker_read(v.leaf());}
        pass("actual-restricted-token-denied-owner-still-reads");
        require(f.cleanup(),"synthetic cleanup incomplete");pass("all-owned-fixtures-cleaned");
        std::printf("ACL_PROBE_RESULT {\"cases_passed\":%zu,\"runner_token_elevated\":%s,\"actual_ntfs_access_checked\":true,\"alternate_account_tested\":false,\"restricted_same_user_token_denied\":true,\"server_guard_changed\":false,\"model_inputs\":0,\"scope\":\"isolated synthetic cache ACL prototype only\"}\n",passed,token.elevated?"true":"false");
        return 0;
    } catch(const std::exception& e) {
        // Only fixed test labels. Never print paths, user SIDs, descriptor bytes or marker data.
        std::fprintf(stderr,"ACL_PROBE_HOLD %s\n",e.what());
        return 1;
    }
}

