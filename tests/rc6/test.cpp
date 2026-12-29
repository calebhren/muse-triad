int main(){
 setenv("MG_PARK_MIB","0",1);
 setenv("MG_OWNER_MIB","3072",1);
 setenv("MG_PREFIX6","1",1);
 mem();
 static State e;
 std::vector<int>a(30000,444),b(30000,555),c(30000,666),d(30000,777);
 assert(e.multi_prefix());
 auto start=[&](int id,const std::vector<int>& ids,int n,int permit=2,int p=0,int hint=0){
    // Model an active conversation whose rewind recovered only the given origin.
    e.select_owner(id,permit);e.hi=p;e.toks.assign(ids.begin(),ids.begin()+p);e.dr->rewound(0);
    e.prefix6_hint(hint);
    return e.resume_chunks(ids.data(),n,p,id);
 };
 auto save=[&](const std::vector<int>& ids,int pos,bool ok=true){
    assert(e.planned && e.skip_to==pos);
    const int slot=e.planned-1,owner=e.store[slot].owner;
    for(int i=e.orig;i<pos;i+=1024){
      e.hi=i+1024;e.toks.assign(ids.begin(),ids.begin()+e.hi);
      e.dr->after_chunk(i,1024,e.full_len);
      e.on_boundary(i,1024);
    }
    assert(!e.store[slot].published);e.finish_request(ok);
    assert(e.charged6(owner)<=size_t(e.park_cap)*e.MiB);
 };
 auto count=[&](int owner){int n=0;for(const auto& s:e.store)if(s.owner==owner && s.published)++n;return n;};
 auto clear=[&](){e.select_owner(0,0);assert(!live && !e.charged6(1) && !e.charged6(2));mem();alloc_left=9999;};
 // Long, short, and hinted long with a large remaining suffix.
 assert(!start(1,a,9216));save(a,8192);
 assert(count(1)==1 && e.seen_owners==1);
 assert(!start(1,b,5952));save(b,5120);
 assert(!start(1,c,16000,2,0,6500));save(c,6144);
 assert(count(1)==3 && e.seen_owners==1);
 for(int i=0;i<20;++i){
    assert(start(1,b,5952)==5120);
    assert(start(1,c,15991)==6144 && !e.dr->inj_hi);
    assert(start(1,a,9277)==8192 && e.dr->inj_hi==8192 && e.dr->inj_lo==9277-3056);
    assert(start(1,c,7409)==6144 && e.dr->inj_hi==6144 && e.dr->inj_lo==7409-3056);
 }
 assert(!start(2,a,9216));save(a,8192);
 assert(!start(2,b,15361));save(b,14336);
 assert(!start(2,c,8100));save(c,7168);
 assert(count(1)==3 && count(2)==3);
 for(int i=0;i<50;++i){
    assert(start(1,b,6581,3)==5120);assert(start(2,b,15361,3)==14336);
    assert(start(1,a,9216,3)==8192);assert(start(2,a,9216,3)==8192);
    assert(start(1,c,7900,3)==6144);assert(start(2,c,7900,3)==7168);
 }
 assert(count(1)==3&&count(2)==3);
 assert(!start(2,d,6100) && !e.planned); // replacement requires repeat
 assert(!start(2,d,6100));save(d,5120);assert(count(1)==3&&count(2)==3);
 assert(!start(2,b,15361,3)); // least recent entry evicted
 assert(start(1,b,6230,3)==5120);
 // Every token in stored prefix and not a single token less must match.
 e.select_owner(1,3);for(int i=0;i<8192;++i){a[i]++;assert(!e.resume6(a.data(),9216,0,1,0)&&!e.planned);a[i]--;}
 for(int i=8192;i<9216;++i){a[i]++;assert(e.resume6(a.data(),9216,0,1,0)==8192);a[i]--;}
 assert(!start(1,a,8192,3)); // request must include at least one fresh row
 assert(start(1,a,8193,3)==8192);
 assert(start(1,a,9216,3,1)==1);
 assert(start(2,d,6100,1)==5120 && !count(1) && count(2)==1);
 clear();
 // Secondary slot errors or pressure must never drop or publish an unrelated entry.
 assert(!start(1,a,9216));save(a,8192);
 assert(!start(1,b,9216));save(b,8192,false);assert(count(1)==1 && live==5);
 assert(!start(1,b,9216));alloc_left=3;save(b,8192);assert(count(1)==1 && live==5);alloc_left=9999;
 assert(!start(1,b,9216));mem(14000,2048,300);save(b,8192);assert(count(1)==1 && live==5);mem();
 assert(!start(1,b,9216));e.M.cards[0].L[3].K[2]=12;save(b,8192);e.M.cards[0].L[3].K[2]=0;
 assert(count(1)==1 && live==5);
 assert(!start(1,b,9216));e.M.cards[1].rfeat[0]=42;save(b,8192);e.M.cards[1].rfeat[0]=0;
 assert(count(1)==1 && live==5);
 assert(start(1,a,9216)==8192);
 assert(!start(2,b,9216));e.select_owner(1,2);assert(!e.pending_slot && count(1)==1 && count(2)==0);
 e.E.imgs.push_back(1);assert(!start(1,a,9216)&&!e.planned);e.E.imgs.clear();
 assert(!start(1,a,9216)&&!e.planned);assert(start(1,a,9216)==8192);
 mem(6143);e.select_owner(1,3);assert(!live);
 clear();
 // Learn a common, shorter system prompt on a near miss.
 assert(!start(1,a,15361));save(a,14336);
 auto x=a;x[8192]=222;
 assert(!start(1,x,15361));save(x,8192);
 assert(start(1,x,15361)==8192 && start(1,a,15361,2,0,4096)==14336);
 assert(start(1,a,10300)==8192);
 clear();
 // Origin bytes and alignment are part of the identity.
 assert(start(1,a,12400,2,123,7310)==123);save(a,7291);
 assert(start(1,a,12400,3,123)==7291);
 for(auto& card:e.M.cards)for(auto& layer:card.L){
   layer.K[4]++;assert(start(1,a,12400,3,123)==123);layer.K[4]--;
   layer.V[6]++;assert(start(1,a,12400,3,123)==123);layer.V[6]--;
 }
 assert(!start(1,a,12400,3));
 assert(start(1,a,12400,3,124)==124);
 assert(start(1,a,12400,3,123)==7291);
 clear();
 // Reject unavailable telemetry and spend at most the configured per-owner budget.
 mem(7300);assert(!start(1,a,9216)&&!e.planned);
 mem(14000,923);assert(!start(1,a,9216)&&!e.planned);
 mem();remove("pressure_mock");assert(!start(1,a,9216)&&!e.planned);
 mem();e.park_cap=800;
 for(auto* q:{&a,&b,&c}){
    assert(!start(1,*q,9216));save(*q,8192);
 }
 assert(e.charged6(1)<=size_t(800)<<20);clear();
 e.park_cap=0;assert(!e.multi_prefix());
 puts("PASS RC6 solo, six slots, longest prefix, strict origins, 8192 mutations, alternating owners, bounded replacement, cancelled saves, pressure failure");
}
