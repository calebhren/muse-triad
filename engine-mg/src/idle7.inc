    // Internal PREP7 is an isolated prefill transaction. The live text and
    // snapshots stay on the host. Back up only the rows that may be written
    // in unused global KV space, never past the current context allocation.
    bool idle7=false;
    struct Copy7 { __half *live,*scratch; size_t elements; };
    using Copies7=std::array<std::vector<Copy7>,3>;
    bool plan7(Copies7& copies,int n){
        const int guard=std::max(hi,n)+M.tmax+WMAX;
        if(guard>=M.ctx || hi<0 || hi<int(toks.size()))return false;
        for(int c=0;c<3;++c){
            auto& layers=M.cards[c].L;
            auto& draft=dr->D[c];
            std::vector<__half*> banks;
            for(auto& l:layers){
                if(l.nk<1 || !l.K || !l.V || l.cap<=0)return false;
                if(!l.swa){
                    if(l.cap!=M.ctx)return false;
                    banks.push_back(l.K+size_t(guard)*HD);
                    banks.push_back(l.V+size_t(guard)*HD);
                }
            }
            if(draft.nk<=0 || banks.empty())return false;
            TriadTail7 tail{banks.size(),size_t(M.ctx-guard)};
            auto push=[&](__half* src,size_t rows){
                if(!src || !tail.reserve(rows))return false;
                copies[c].push_back({src,banks[tail.bank]+tail.offset*HD,rows*HD});
                return true;
            };
            for(auto& l:layers)for(int j=0;j<l.nk;++j){
                const size_t rows=l.swa?l.cap:n, at=size_t(j)*l.cap*HD;
                if(!push(l.K+at,rows)||!push(l.V+at,rows))return false;
            }
            for(auto& l:draft.L){
                const size_t rows=size_t(D2RING)*draft.nk;
                if(!push(l.K,rows)||!push(l.V,rows))return false;
            }
        }
        return true;
    }
    void transfer7(const Copies7& copies,bool restore){
        all3([&](int c){
            CK(cudaSetDevice(c));
            auto st=M.cards[c].st;
            for(auto b:copies[c]){
                auto src=restore ? b.scratch:b.live, dst=restore ? b.live:b.scratch;
                CK(cudaMemcpyAsync(dst,src,b.elements*sizeof(__half),cudaMemcpyDeviceToDevice,st));
                if(restore)CK(cudaMemsetAsync(b.scratch,0,b.elements*sizeof(__half),st));
            }
            CK(cudaStreamSynchronize(st));
        });
    }
    int prepare7(int owner,const std::vector<int>& title,const std::vector<int>& ids,
                 const std::function<bool()>& stop) override {
        const int n=int(ids.size());
        if(optflow("MG_RESUME7")!=1 || !multi_prefix() || !dr || !g_il || pk.budget ||
           M.compact || M.tmax!=1024 || pk.keep<1 || had_image || !E.imgs.empty() ||
           pending_slot || planned || owner<1 || owner>2 || n<=4096 || n>32768 ||
           title.size()>256 || !imgs_ok(ids.data(),n) || (!title.empty() && !imgs_ok(title.data(),title.size())) ||
           Parker::avail_mib()<allocation_floor || !capacity_now() || stop())return 0;
        Copies7 copies;
        if(!plan7(copies,n))return 0;
        dr->flush();
        const int lo=dr->inj_lo, up=dr->inj_hi, top=dr->top;
        const int prev_hi=hi, prev_owner=live_owner, prev_np=nprompt, prev_row=row0;
        const int prior_permit=permit, prior_hint=prefix6_limit;
        transfer7(copies,false);
        auto live=std::move(toks);
        auto saved=std::move(snaps);
        auto old_probe=std::move(probes[owner-1]);
        toks.clear();snaps.clear();hi=nprompt=0;dr->rewound(0);
        idle7=true;live_owner=owner;permit=2;parking=false;park_writes=-1;
        prefix6_limit=n-1;
        int result=0;
        if(!title.empty() && !stop()){
            prefill(title.data(),int(title.size()),[&](int){return !stop();});
            rewind(common(toks,ids.data(),n-1));
        }
        if(!stop()){
            const int start=int(toks.size());
            const int kept=resume_chunks(ids.data(),n,start,owner);
            if(kept>start)result=2; // already cached
            else if(planned){
                prefill(ids.data()+start,n-start,[&](int){return !stop();});
                if(pending_slot && store[pending_slot-1].age && !stop())result=1;
            }
        }
        finish_request(result==1);
        dr->flush();
        transfer7(copies,true);
        dr->inj_lo=lo;dr->inj_hi=up;dr->top=top;dr->pend=0;
        toks=std::move(live);snaps=std::move(saved);hi=prev_hi;nprompt=prev_np;row0=prev_row;
        live_owner=prev_owner;permit=prior_permit;prefix6_limit=prior_hint;
        probes[owner-1]=std::move(old_probe);
        idle7=false;parking=false;planned=pending_slot=0;park_writes=-1;
        return result;
    }
