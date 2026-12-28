"""Run from the KV checkout. Stress global bank routing and cross-block offsets."""
import subprocess, tempfile
from pathlib import Path
src=Path('tests/test_owner_park.cpp').read_text().split('int main()')[0]
src=src.replace('array<Layer,4>L','array<Layer,52>L')
src+=r'''
int main(){
    static State e;
    const int n=10243;
    for(int i=0;i<52;i++)for(int c=0;c<3;c++){
        auto &l=e.M.cards[c].L[i];
        l.swa=i%4!=3;
        if(l.swa)continue;
        l.nk=(i/4%3==c)?2:1;
    }
    for(int i=3;i<52;i+=4){
        int cross=i/4%3;
        auto &dual=e.M.cards[cross].L[i];
        for(int j=0;j<2;j++){
            auto &l=e.M.cards[(cross+1+j)%3].L[i];
            for(int p=0;p<n;p++){
                dual.K[j*dual.cap+p]=l.K[p]=i*777+p+j*333;
                dual.V[j*dual.cap+p]=l.V[p]=i*555+p+j*111;
            }
        }
    }
    Conv v;
    assert(!e.unique_global(v,n,true));
    for(int h=0;h<45;h++){
       std::vector<char*> t{e.pk.pool.get()};
       // Park the acquired buffers until every required block is present.
       v.kv[0].push_back(t[0]);
    }
    for(auto p:v.kv[0])e.pk.pool.free_.push_back(p);
    v.kv[0].clear();
    assert(e.unique_global(v,n,true));
    assert(v.blocks()>30);
    for(int i=3;i<52;i+=4)for(int c=0;c<3;c++){
        auto &l=e.M.cards[c].L[i];
        memset(l.K,0x01,sizeof l.K);
        memset(l.V,0x01,sizeof l.V);
    }
    assert(e.unique_global(v,n,false));
    for(int i=3;i<52;i+=4){
        int cross=i/4%3;
        auto &dual=e.M.cards[cross].L[i];
        for(int j=0;j<2;j++){
            auto &l=e.M.cards[(cross+1+j)%3].L[i];
            for(int p=0;p<n;p++){
                assert(dual.K[j*dual.cap+p]==l.K[p] && l.K[p]==i*777+p+j*333);
                assert(dual.V[j*dual.cap+p]==l.V[p] && l.V[p]==i*555+p+j*111);
            }
            assert(l.V[n]==257 && dual.K[j*dual.cap+n]==257);
        }
    }
    auto x=v.kv[2].back();v.kv[2].pop_back();assert(!e.unique_global(v,n,false));v.kv[2].push_back(x);
    e.M.cards[0].L[51].nk=1;assert(!e.unique_global(v,n,false));
    printf("PASS 52 layers, 13 global, %zu blocks, split offsets, poison, truncated and invalid layouts\n",v.blocks());
    for(auto &bank:v.kv)for(auto &p:bank)cudaFreeHost(p);
    for(auto p:e.pk.pool.free_)cudaFreeHost(p);
    assert(live==0);
}
'''
with tempfile.TemporaryDirectory() as td:
    t=Path(td)
    for f in ['mg_park.cuh','boundary.inc']:
        s=(Path('engine-mg/src')/f).read_text()
        (t/f).write_text(s.replace('32 << 20','32 << 10').replace('/proc/','mock/'))
    (t/'test.cpp').write_text(src)
    subprocess.run(['g++-13','-O1','-std=c++17','-fsanitize=address,undefined','-fno-pie','-no-pie','test.cpp','-o','test'],cwd=t,check=True)
    subprocess.run(['./test'],cwd=t,check=True)
