int main(){
 setenv("MG_PARK_MIB","0",1); setenv("MG_OWNER_MIB","3072",1);
 setenv("MG_PREFIX6","1",1);setenv("MG_RESUME7","1",1);
 mem();
 static State e;
 std::vector<int> ids(9216,444),title(30,444);
 title[6]=55;
 e.select_owner(1,2);
 e.toks.assign(12000,121);e.hi=12001;e.nprompt=11234;
 e.dr->inj_lo=100;e.dr->inj_hi=12000;e.dr->top=12000;
 for(auto& c:e.M.cards)for(auto& l:c.L){
    for(int j=0;j<l.nk;j++)for(int i=0;i<std::min(l.cap,12001);i++){
        l.K[l.cap*j+i]=i+21;l.V[l.cap*j+i]=i+85;
    }
 }
 for(auto& d:e.d.D)for(auto& l:d.L)for(int i=0;i<D2RING;i++)l.K[i]=i+3,l.V[i]=i+6;
 State::Copies7 ok;assert(e.plan7(ok,9216));
 static const auto before=e.M;
 static const auto draft=e.d;
 auto run=[&](int interrupt){
    int checks=0;
    int code=e.prepare7(2,title,ids,[&]{return ++checks==interrupt || (interrupt && checks>=interrupt);});
    assert(!memcmp(&e.M,&before,sizeof before) && !memcmp(&e.d,&draft,sizeof draft));
    assert(e.live_owner==1 && e.nprompt==11234 && e.hi==12001 && e.toks==std::vector<int>(12000,121));
    assert(!e.idle7 && !e.planned && !e.pending_slot && !e.charged6(1));
    return code;
 };
 for(int i=1;i<=12;i++){assert(!run(i));assert(!e.charged6(2));}
 assert(run(0)==1);assert(e.charged6(2));
 assert(run(0)==2);
 e.had_image=true;assert(!run(0));e.had_image=false;
 e.hi=59990; State::Copies7 copies;assert(!e.plan7(copies,9216));
 e.hi=12001;mem(7000);assert(!run(0));
 e.select_owner(0,0);assert(live==0);
 puts("PREP7 rank, tail, interrupt, restore and admission checks passed");
}
