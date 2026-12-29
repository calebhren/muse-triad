int main(){
 setenv("MG_PARK_MIB","0",1);setenv("MG_OWNER_MIB","3072",1);
 setenv("MG_PREFIX6","1",1);setenv("MG_PREFIX6_CHUNKS","7",1);mem();
 static State e;assert(e.multi_prefix()&&e.prefix6_chunks==7);
 for(int c=0;c<3;c++){
   e.dr->D[c].nk=c==2?2:3;
   for(int i=0;i<52;i++){
      auto& l=e.M.cards[c].L[i];
      l.swa=i%4!=3;l.nk=(l.swa?2:(i/4)%3)==c?2:1;
      l.cap=l.swa?3072:917504;
   }
 }
 auto cost=[&](int p,int blocks,bool park){
    e.parking=park;
    const auto expected=e.compact_estimate(p+1024*blocks,p)+e.slack_bytes;
    // Independent formula from TP3 head routing and block packing.
    size_t check=3*1024*6656*5*2+(p+1024*blocks)*4+6*(1<<20)+2*52*p*4*128*4;
    auto q=[](size_t bytes){return ((bytes+33554431)/33554432)*33554432;};
    for(int c=0;c<3;c++){
      size_t global=park?(c==0?8:9):(c==0?18:17);
      check+=q(global*512*(p+1024*blocks));
      size_t rings=(c==2?78:39)+(park?0:(c==2?2:3)*5);
      check+=q(rings*512*3072);
    }
    assert(expected==check);return expected;
 };
 for(int i=0;i<=256;i++){
    for(int b=4;b<=100;++b)cost(i,b,true);
    for(int b=4;b<=6;++b)cost(i,b,false);
 }
 assert((cost(0,5,false)>>20)==745 && (cost(0,8,true)>>20)==617);
 assert((cost(0,14,true)>>20)==649 && (cost(0,97,true)>>20)==1769);
 const auto L=cost(0,97,true),S=cost(0,5,false),M=cost(0,14,true);
 assert(L+S+M>3072*e.MiB && L+S<3072*e.MiB);
 std::vector<int> a(131073,555);
 auto plan=[&](int n,int hint=0){
    e.select_owner(1,2);e.prefix6_hint(hint);
    assert(e.resume_chunks(a.data(),n,0,1)==0);
    int r=e.planned?e.skip_to:0;
    e.finish_request(false);
    return r;
 };
 assert(!plan(131073));
 assert(plan(14000)==7168 && plan(11600,5200)==5120 && plan(14000,4096)==4096);
 assert(plan(14000,4000)==7168 && !plan(4096));
 assert(plan(4097)==4096);
 // Budget enforcement when retaining 2 existing long/short slots.
 e.store[0].owner=e.store[2].owner=1;e.store[0].charge=L;e.store[2].charge=S;
 assert(plan(10800)==7168); // 3067 MiB just fits
 a[0]++;e.store[2].charge=cost(0,24,true);
 assert(!plan(10800));
 assert(plan(10800)==7168); // second sighting allows LRU replacement
 assert(e.charged6(1)<=3072*e.MiB && e.charged6(2)==0);
 puts("PASS RC6 exact 52-layer TP3 geometry, 25700 size checks, hint and chunk caps, 3 GiB owner budget");
}
