// mg_park.cuh (22 Dec 2026): what saves reading a conversation again, included by mg.cu inside namespace mg before MgServe.
//  - Snap: the window layers' rings (and the drafter's) as they were after a prompt's last token, in page-locked RAM. A chat's next prompt
//    leaves the last reply's reasoning out, so it goes on from there; when the reply wrote more than the rings keep beside the window
//    (1,024 tokens) the engine had to read everything from 0. Now it goes back to the snapshot (~10 ms).
//  - Conv: a whole conversation (its tokens, snapshots, the global layers' K and V) in RAM while another one uses the cards: 13 KB a token,
//    ~10 GB/s each way. MG_PARK_MIB (default 8192, at most a quarter of the free RAM; 0: off), the longest unused goes first.
// Every byte comes back as it was: the replies do not change.
#pragma once

struct HostPool {   // page-locked blocks, kept for the next use
    static constexpr size_t BLK = (size_t) 32 << 20;
    std::vector<char*> free_;
    bool roundtrip=false;
    std::atomic<bool> mismatch{false};
    std::atomic<size_t> tested{0};
    size_t total = 0;
    char* get() {
        if (free_.empty()) {
            char* p;
            CK(cudaHostAlloc((void**) &p, BLK, cudaHostAllocPortable));
            total += BLK;
            return p;
        }
        char* p = free_.back();
        free_.pop_back();
        return p;
    }
    void put(std::vector<char*>& v) {
        free_.insert(free_.end(), v.begin(), v.end());
        v.clear();
    }
};
struct Snap {
    bool target_only = false;
    int pos = 0, hi = 0, d_lo = 0, d_hi = 0, d_top = 0;   // hi: MgServe's (what the rings hold: [hi - cap, hi))
    std::vector<char*> h[3];
};
struct Conv {
    std::vector<int> toks;
    int nprompt = 0;
    std::vector<Snap> snaps;
    std::vector<char*> kv[3];
    long used = 0;
    size_t blocks() const {
        size_t n = kv[0].size() + kv[1].size() + kv[2].size();
        for (auto& s : snaps) n += s.h[0].size() + s.h[1].size() + s.h[2].size();
        return n;
    }
};
struct Parker {
    static int avail_mib() {   // (page-locked memory cannot be swapped: at most a quarter of what is free at the start)
        if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[128];
            long kb = -1;
            while (kb < 0 && std::fgets(line, sizeof line, f)) std::sscanf(line, "MemAvailable: %ld", &kb);
            std::fclose(f);
            if (kb >= 0) return (int) (kb >> 10);
        }
        return 0; // optional storage fails closed
    }
    Model& M;
    Drafter* dr;
    HostPool pool;
    std::vector<Conv> parked;
    long clock_ = 0;
    size_t budget = (size_t) (env("MG_PARK_MIB") ? std::max(0, std::atoi(env("MG_PARK_MIB"))) : std::min(8192, avail_mib() / 4)) << 20;
    int keep = env("MG_SNAPS") ? std::max(0, std::atoi(env("MG_SNAPS"))) : 3;   // snapshots of the conversation on the cards
    Parker(Model& m, Drafter* d) : M(m), dr(d) {}
    // a card's memory pieces to / from blocks, one after another
    struct Copier {
        HostPool& pool;
        std::vector<char*>& v;
        bool save;
        cudaStream_t st;
        size_t at = 0;
        void operator()(void* dev, size_t n) {
            char* d = (char*) dev;
            while (n) {
                const size_t b = at / HostPool::BLK, o = at % HostPool::BLK, m = std::min(n, HostPool::BLK - o);
                if (save && b >= v.size()) v.push_back(pool.get());
                if (save) CK(cudaMemcpyAsync(v[b] + o, d, m, cudaMemcpyDeviceToHost, st));
                else if(pool.roundtrip){
                    // Audited mode only: destroy the addressed region, restore
                    // it and compare every byte before permitting continuation.
                    CK(cudaMemsetAsync(d,0xA5,m,st));
                    CK(cudaMemcpyAsync(d,v[b]+o,m,cudaMemcpyHostToDevice,st));
                    std::vector<unsigned char> check(m);
                    CK(cudaMemcpyAsync(check.data(),d,m,cudaMemcpyDeviceToHost,st));
                    CK(cudaStreamSynchronize(st));
                    if(std::memcmp(check.data(),v[b]+o,m)!=0)pool.mismatch.store(true);
                    pool.tested.fetch_add(m);
                }else CK(cudaMemcpyAsync(d, v[b] + o, m, cudaMemcpyHostToDevice, st));
                d += m, at += m, n -= m;
            }
        }
    };
    void rings(Snap& s, bool save) {   // the window layers' rows (all, or the first pos), the drafter's
        all3([&](int c) {
            CK(cudaSetDevice(c));
            Card& K = M.cards[c];
            std::vector<char*>& v = s.h[c];
            Copier cp{pool, v, save, K.st};
            for (auto& L : K.L)
                if (L.swa) {
                    const size_t n = (size_t) std::min(L.cap, s.pos) * HD * 2;
                    for(int j=0;j<L.nk;j++) {
                        size_t a=size_t(j)*L.cap*HD;
                        cp(L.K+a,n),cp(L.V+a,n);
                    }
                }
            if (dr && !s.target_only)
                for (auto& L : dr->D[c].L) {
                    const size_t n = (size_t) std::min(D2RING, s.pos + WMAX) * dr->D[c].nk * HD * 2;
                    cp(L.K,n),cp(L.V,n);
                }
            CK(cudaStreamSynchronize(K.st));
        });
    }
    void reserve(Snap& s) {   // (the pool is not for two threads: blocks first)
        for(int c=0;c<3;c++){
            size_t n=0;
            for(auto& L:M.cards[c].L) if(L.swa) n+=size_t(std::min(L.cap,s.pos))*HD*4*L.nk;
            if(dr && !s.target_only) n+=size_t(D2L)*std::min(D2RING,s.pos+WMAX)*dr->D[c].nk*HD*4;
            while(s.h[c].size()*HostPool::BLK<n) s.h[c].push_back(pool.get());
        }
    }
    void drop(Snap& s) {
        for (int c = 0; c < 3; ++c) pool.put(s.h[c]);
    }
    void take(std::vector<Snap>& snaps, int pos, int hi, bool target_only=false) {
        if (keep <= 0 || pos < 32) return;
        if (dr) dr->flush();
        for (size_t i = 0; i < snaps.size();)
            if (snaps[i].pos >= pos) drop(snaps[i]), snaps.erase(snaps.begin() + (long) i);
            else ++i;
        while ((int) snaps.size() >= keep) drop(snaps[0]), snaps.erase(snaps.begin());
        Snap s;
        s.target_only=target_only;
        s.pos = pos, s.hi = hi;
        if (dr) s.d_lo = dr->inj_lo, s.d_hi = dr->inj_hi, s.d_top = dr->top;
        reserve(s);
        rings(s, true);
        snaps.push_back(std::move(s));
    }
    void restore(Snap& s) {
        if (dr) dr->flush();
        rings(s, false);
        if (dr && s.target_only) { dr->rewound(0); return; }
        if (dr) dr->inj_lo = s.d_lo, dr->inj_hi = s.d_hi, dr->top = s.d_top, dr->pend = 0;
    }
    // the global layers' rows [0, n) of a conversation
    void global_kv(Conv& v, int n, bool save) {
        if(save) for(int c=0;c<3;c++){
            size_t bytes=0;
            for(auto& L:M.cards[c].L) if(!L.swa) bytes+=size_t(n)*HD*4*L.nk;
            while(v.kv[c].size()*HostPool::BLK<bytes) v.kv[c].push_back(pool.get());
        }
        all3([&](int c) {
            CK(cudaSetDevice(c));
            Card& K = M.cards[c];
            Copier cp{pool, v.kv[c], save, K.st};
            for (auto& L : K.L)
                if (!L.swa) for(int j=0;j<L.nk;j++){
                    size_t a=size_t(j)*L.cap*HD;
                    cp(L.K+a,size_t(n)*HD*2),cp(L.V+a,size_t(n)*HD*2);
                }
            CK(cudaStreamSynchronize(K.st));
        });
    }
    void release(Conv& v) {
        for (int c = 0; c < 3; ++c) pool.put(v.kv[c]);
        for (auto& s : v.snaps) drop(s);
        v.snaps.clear();
    }
    size_t held() const {
        size_t n = 0;
        for (auto& p : parked) n += p.blocks();
        return n * HostPool::BLK;
    }
    // the conversation on the cards into RAM (its first nprompt tokens: what a later prompt can share), its snapshots with it
    bool park(const std::vector<int>& toks, int nprompt, std::vector<Snap>& snaps) {
        size_t need = 0;
        for(auto& rank:M.cards){
            size_t bytes=0;
            for(auto& layer:rank.L) if(!layer.swa) bytes+=size_t(nprompt)*HD*4*layer.nk;
            need+=((bytes+HostPool::BLK-1)/HostPool::BLK)*HostPool::BLK;
        }
        for (auto& s : snaps) need += (s.h[0].size() + s.h[1].size() + s.h[2].size()) * HostPool::BLK;
        if (budget == 0 || need > budget || snaps.empty()) return false;
        Conv v;
        v.toks.assign(toks.begin(), toks.begin() + nprompt);
        v.nprompt = nprompt, v.used = ++clock_;
        const double t0 = now_s();
        while (!parked.empty() && held() + need > budget) {
            size_t o = 0;
            for (size_t i = 1; i < parked.size(); ++i)
                if (parked[i].used < parked[o].used) o = i;
            release(parked[o]);
            parked.erase(parked.begin() + (long) o);
        }
        global_kv(v, nprompt, true);
        v.snaps = std::move(snaps);
        snaps.clear();
        parked.push_back(std::move(v));
        std::fprintf(stderr, "mg serve: a conversation of %d tokens parked in RAM in %.0f ms (%zu parked, %.1f GiB)\n", nprompt, (now_s() - t0) * 1e3, parked.size(),
                     held() / 1073741824.0);
        return true;
    }
};
