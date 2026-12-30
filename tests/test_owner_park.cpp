// Compile with g++ -std=c++17 against copies of the production headers.
// Only the virtual device transfers, sizes and /proc data sources are simulated.
#include <vector>
#include <array>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <cassert>
#include <cstdint>
using cudaStream_t=int;
using __half=uint16_t;
constexpr int HD=1, D2FC=1,D2L=1,WMAX=8,D2RING=3072,VOCAB=202048;
bool g_il=true;
int optflow(const char*){return 4;}
auto env(const char* k){return std::getenv(k);}
double now_s(){return 0.;}
template<class T>void all3(T fn){for(int i=0;i<3;i++)fn(i);}
int cudaSetDevice(int){return 0;}
int cudaStreamSynchronize(int){return 0;}
int cudaMemsetAsync(void* p,int k,size_t n,int){memset(p,k,n);return 0;}
int cudaMemcpyAsync(void* p,const void* q,size_t n,int,int){std::memcpy(p,q,n);return 0;}
int alloc_left=100,live=0;
int cudaHostAlloc(void** p,size_t,int){
 if(!alloc_left--)return 1;
 *p=calloc(1,128*1024);++live;return 0;
}
int cudaGetLastError(){return 0;}
int cudaFreeHost(void* p){free(p);--live;return 0;}
constexpr int cudaHostAllocPortable=0,cudaErrorMemoryAllocation=1,cudaMemcpyDeviceToHost=2,cudaMemcpyHostToDevice=3;
#define CK(x) assert(!(x))
struct Layer{ bool swa=false; int cap=32768,nk=1; __half K[65536]={},V[65536]={}; };
struct Card{int st=0; __half rfeat[1024]={}; std::array<Layer,4>L;int nk=1;
 Card(){for(int i=0;i<3;i++){L[i].swa=true;L[i].cap=3072;}}};
struct Model{Card cards[3];Model(){cards[0].L[3].nk=2;}bool compact=false;int tmax=1024;};
struct Drafter{
 int top=0,pend=0,inj_lo=0,inj_hi=0;struct Draft{int nk=1;std::array<Layer,1>L;}D[3];
 void flush(){assert(!pend);}
 void rewound(int p){if(!p)inj_lo=inj_hi=top=pend=0;}
 void after_chunk(int pos,int n,int end){if(pos+n>end-3056){inj_lo=end-3056;inj_hi=top=pos+n;}}
};
#include "mg_park.cuh"
struct Base{
 virtual void finish_request(bool)=0;
 virtual int resume_chunks(const int*,int,int,int)=0;
 virtual void prefix6_hint(int) {}
    virtual void select_owner(int,int)=0;
};
struct State:Base{
 Model M; Drafter d; Drafter* dr=&d; Parker pk{M,dr};
 struct{std::vector<int>imgs;}E;
 int nprompt=0,hi=0,short_read=16;
 std::vector<Snap>snaps;std::vector<int>toks,wtok;
 int common(const std::vector<int>&x,const int*y,int n){
 int k=0;while(k<int(x.size())&&k<n&&x[k]==y[k])++k;return k;}
#ifdef TRIAD_TEST7
#include "idle7.inc"
#else
 bool idle7=false;
#endif
#include "boundary.inc"
};
void mem(int mb=14000,int swap=2048,int written=20){
 auto f=fopen("meminfo","w");fprintf(f,"MemFree: 4194304 kB\nMemAvailable: %d kB\nSwapFree: %d kB\n",1024*mb,1024*swap);fclose(f);
 f=fopen("pressure_mock","w");fprintf(f,"full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n");fclose(f);
 f=fopen("vmstat","w");fprintf(f,"pswpout %d\n",written);fclose(f);
}
int main(){
 setenv("MG_PARK_MIB","0",1);setenv("MG_OWNER_MIB","800",1);
 mem(); static State e;
 e.permit=2; assert(e.headroom(800));mem(14000,2048,24);assert(e.headroom(0));
 mem(14000,2046,24);assert(!e.headroom(0));mem();
 remove("pressure_mock");assert(!e.headroom(0));mem();
 std::vector<int>a(20000,444),b=a;b[0]=666;
 auto start=[&](int id,std::vector<int>& ids,int n,int permit=2){
    e.select_owner(id,permit);return e.resume_chunks(ids.data(),n,0,id);
 };
 auto save=[&](int pos,bool ok){
    assert(e.planned && e.skip_to==pos);
    const int slot=e.planned-1;
    for(int i=0;i<pos;i+=1024){
      e.hi=i+1024;e.toks.assign(a.begin(),a.begin()+e.hi);
      e.dr->after_chunk(i,1024,e.full_len);
      e.on_boundary(i,1024);
    }
    assert(!e.store[slot].published);
    e.finish_request(ok);
 };
 assert(!start(1,a,9216)&&!e.planned); // solo
 assert(!start(2,a,560));
 assert(!start(1,a,9216)&&e.planned);
 e.select_owner(2,2);assert(!e.store[0].owner); // abandoned before boundary
 assert(!start(1,a,9216));save(8192,false);assert(!live); // cancelled after save
 e.select_owner(2,2);assert(!start(1,a,9216));alloc_left=3;save(8192,true);
 assert(!live && !e.store[0].owner);alloc_left=100;
 e.select_owner(2,2);assert(!start(1,a,9216));mem(14000,2048,280);save(8192,true);
 assert(!live && !e.store[0].owner);mem();
 e.select_owner(2,2);assert(!start(1,a,9216));
 auto &dual=e.M.cards[0].L[3], &lo=e.M.cards[1].L[3], &high=e.M.cards[2].L[3];
 dual.K[5]=77;save(8192,true);assert(!live && !e.store[0].owner);
 e.select_owner(2,2);assert(!start(1,a,9216));
 lo.K[5]=77;dual.V[32768+5]=high.V[5]=92;
 e.M.cards[1].L[0].K[5]=271;save(8192,true);
 assert(e.store[0].published && live==5);
 assert(!start(2,a,9216)); // identical prompt, wrong authenticated owner
 e.finish_request(false);e.M.cards[1].L[0].K[5]=0;
 dual.K[5]=lo.K[5]=dual.V[32768+5]=high.V[5]=0;
 assert(start(1,a,9350)==8192 && e.M.cards[1].L[0].K[5]==271);
 assert(dual.K[5]==77 && lo.K[5]==77 && dual.V[32768+5]==92 && high.V[5]==92);
 assert(e.dr->inj_lo==9350-3056 && e.dr->top==8192);
 e.select_owner(2,2);assert(start(1,a,12000)==8192 && !e.dr->top);
 e.select_owner(2,2);assert(!start(1,b,9216)); // different prefix
 e.finish_request(false);
 assert(!start(2,a,9216));save(8192,true);
 assert(e.store[0].published && e.store[1].published && live==10);
 for(int id:{1,2,1,2}){
    assert(start(id,a,9216,3)==8192 && live==10);
    assert(!e.planned && !e.headroom(0));
 }
 assert(!start(1,b,9216,3) && !e.planned && live==10);
 assert(start(2,a,9216,3)==8192);
 assert(start(1,a,9216,1)==8192 && live==5 && !e.store[1].owner);
 assert(!start(2,a,9216));save(8192,true);
 mem(7250);
 e.select_owner(2,3);assert(!e.store[0].owner && live==5);
 mem(6143);
 e.select_owner(1,3);assert(!live);mem();
 assert(!start(2,a,9216));save(8192,true);
 e.select_owner(2,4);assert(!live);
 e.select_owner(2,2);e.E.imgs.push_back(1);assert(!start(1,a,9216)&&!e.planned);e.E.imgs.clear();
 e.select_owner(2,2);assert(!start(1,a,9216,0)&&!live);
 e.select_owner(2,2);mem(14000,128);assert(!start(1,a,9216)&&!e.planned);
 mem();e.select_owner(2,2);assert(!start(1,a,9216,1)&&!e.planned);
 remove("meminfo");assert(Parker::avail_mib()==0);
 puts("PASS owner, solo, partial, cancellation, allocation failure, swap, replay, extension, isolation, mutation, media, pressure");
}
