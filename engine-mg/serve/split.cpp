// Only linked into the dedicated mg_video encoder. GGML sees one execution
// device (middle P100). Back its single large projector buffer with pages
// from all three physical GPUs. Normal allocations keep their CUDA semantics.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstdlib>
#include <mutex>
#include <cstdio>
#include <algorithm>
namespace {
constexpr size_t MB=1ull<<20;
struct Store {
  CUdeviceptr base=0;
  size_t total=0, len[3]={};
  void close(){
    if(!base)return;
    size_t pos=0;
    for(auto n:len)if(n){cuMemUnmap(base+pos,n);pos+=n;}
    cuMemAddressFree(base,total);
    *this=Store{};
  }
} buf;
std::mutex lock;
static bool ok(CUresult r,int line){
  if(r==CUDA_SUCCESS)return true;
  const char* what="";cuGetErrorName(r,&what);
  fprintf(stderr,"vision split error %d %s\n",line,what);return false;
}
#define CHECK(x) if(!ok((x),__LINE__))return false
bool create(size_t bytes) {
  // CUDA_VISIBLE_DEVICES=1,0,2 ; primary is physical middle, followed by the two outer cards.
  int count,active;
  CHECK(cuDeviceGetCount(&count)); CHECK(cuCtxGetDevice(&active));
  if(count!=3 || active!=0)return false;
  CUmemAllocationProp prop={};prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
  size_t gran=0;
  for(int i=0;i<3;i++){
    prop.location.id=i;
    size_t g;
    CHECK(cuMemGetAllocationGranularity(&g,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    gran=std::max(gran,g);
  }
  auto round=[&](size_t n){return (n+gran-1)/gran*gran;};
  auto amount=[&](const char* key,int fallback){
    int m=getenv(key)?atoi(getenv(key)):fallback;
    return round(size_t(std::clamp(m,0,1500))*MB);};
  buf.total=round(bytes);
  size_t a=amount("VISION_0",444),b=amount("VISION_2",948);
  if(a+b>buf.total)return false;
  size_t portions[]={buf.total-a-b,a,b};
  CHECK(cuMemAddressReserve(&buf.base,buf.total,0,0,0));
  size_t pos=0;
  for(int i=0;i<3;i++){
    size_t n=portions[i];if(!n)continue;
    prop.location.id=i;
    CUmemGenericAllocationHandle h;
    CHECK(cuMemCreate(&h,n,&prop,0));
    CUresult r=cuMemMap(buf.base+pos,n,0,h,0);
    cuMemRelease(h);
    CHECK(r);
    buf.len[i]=n;
    pos+=n;
  }
  CUmemAccessDesc access={};
  access.location.type=CU_MEM_LOCATION_TYPE_DEVICE;access.location.id=0;
  access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CHECK(cuMemSetAccess(buf.base,buf.total,&access,1));
  fprintf(stderr,"vision split physical MiB %zu %zu %zu\n",a/MB,portions[0]/MB,b/MB);
  return true;
}
}
extern "C" cudaError_t cudaMalloc(void** p,size_t bytes) {
  static auto orig=reinterpret_cast<decltype(&cudaMalloc)>(dlsym(RTLD_NEXT,"cudaMalloc"));
  if(bytes>16*MB)fprintf(stderr,"vision allocation %.2f MiB\n",double(bytes)/MB);
  if(bytes>=1450*MB && bytes<=1750*MB && getenv("MG_SPLIT_VISION")){
    std::lock_guard<std::mutex> l(lock);
    if(buf.base)return cudaErrorMemoryAllocation;
    if(!create(bytes)){buf.close();*p=nullptr;return cudaErrorMemoryAllocation;}
    *p=(void*)buf.base;return cudaSuccess;
  }
  return orig(p,bytes);
}
extern "C" cudaError_t cudaFree(void* p) {
  static auto orig=reinterpret_cast<decltype(&cudaFree)>(dlsym(RTLD_NEXT,"cudaFree"));
  if(p){
    std::lock_guard<std::mutex> l(lock);
    if((CUdeviceptr)p==buf.base){
      auto r=cudaDeviceSynchronize();buf.close();return r;
    }
  }
  return orig(p);
}
