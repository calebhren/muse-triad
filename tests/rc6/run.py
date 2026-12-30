from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

here=Path(__file__).resolve().parent
src=here.parent.parent
m=(src/'tests/test_owner_park.cpp').read_text()
m=m.replace('int optflow(const char*){return 4;}', 'int optflow(const char* k){return std::getenv(k)?std::atoi(std::getenv(k)):std::strcmp(k,"MG_BOUNDARY")?0:4;}')
with TemporaryDirectory() as temp:
    p=Path(temp)
    for name in ['boundary.inc','mg_park.cuh','idle7.inc','idle_tail7.h']:
        data=(src/'engine-mg/src'/name).read_text().replace('/proc/pressure/memory','pressure_mock').replace('/proc/','')
        (p/name).write_text(data)
    geometry=m.split('int main()')[0].replace('HD=1, D2FC=1,D2L=1','HD=128, D2FC=33280,D2L=5').replace('array<Layer,4>L','array<Layer,52>L')+(here/'geometry.cpp').read_text()
    idle='#define TRIAD_TEST7\n#include "idle_tail7.h"\n#include <functional>\nconstexpr int cudaMemcpyDeviceToDevice=4;\n'+m.split('int main()')[0]
    idle=idle.replace('struct Model{','struct Model{int ctx=32768;').replace('struct Base{','struct Base{virtual int prepare7(int,const std::vector<int>&,const std::vector<int>&,const std::function<bool()>&)=0;')
    idle=idle.replace('32768','60000').replace('65536','120000')
    idle=idle.replace('#include "idle7.inc"', '''int row0=0;
 int rewind(int p){toks.resize(p);hi=p;return p;}
 int prefill(const int* ids,int n,const std::function<bool(int)>& check){
    for(int i=0;i<n;i+=1024){
        const int pos=toks.size(), t=std::min(n-i,1024);
        for(auto& c:M.cards)for(auto& l:c.L)for(int j=0;j<l.nk;j++)for(int a=0;a<t;a++)
            l.K[l.cap*j+(pos+a)%l.cap]=l.V[l.cap*j+(pos+a)%l.cap]=33;
        for(auto& d:dr->D)for(auto& l:d.L)for(int a=0;a<D2RING;a++)l.K[a]=l.V[a]=88;
        hi=pos+t;toks.insert(toks.end(),ids+i,ids+i+t);
        dr->after_chunk(pos,t,full_len);
        if(!check(i+t))break;
        if(planned)on_boundary(pos,t);
        if(!planned)break;
    }
    return -1;
 }
#include "idle7.inc"''')+(here/'idle.cpp').read_text()
    for name,data in [('idle',idle),('geometry',geometry),('base',m),('prefix',m.split('int main()')[0]+(here/'test.cpp').read_text())]:
        (p/(name+'.generated.cpp')).write_text(data)
        subprocess.run(['g++-13','-std=c++17','-g','-O1','-fsanitize=address,undefined','-no-pie','-fno-pie',name+'.generated.cpp','-o',name],cwd=p,check=True)
        with (p/(name+'.log')).open('w') as log:
            r=subprocess.run(['./'+name],cwd=p,stderr=log)
            if r.returncode:
                log.flush();print((p/(name+'.log')).read_text()[-1000:]);r.check_returncode()
