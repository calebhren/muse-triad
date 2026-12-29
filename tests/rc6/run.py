from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

here=Path(__file__).resolve().parent
src=here.parent.parent
m=(src/'tests/test_owner_park.cpp').read_text()
m=m.replace('int optflow(const char*){return 4;}', 'int optflow(const char* k){return std::getenv(k)?std::atoi(std::getenv(k)):std::strcmp(k,"MG_BOUNDARY")?0:4;}')
with TemporaryDirectory() as temp:
    p=Path(temp)
    for name in ['boundary.inc','mg_park.cuh']:
        data=(src/'engine-mg/src'/name).read_text().replace('/proc/pressure/memory','pressure_mock').replace('/proc/','')
        (p/name).write_text(data)
    geometry=m.split('int main()')[0].replace('HD=1, D2FC=1,D2L=1','HD=128, D2FC=33280,D2L=5').replace('array<Layer,4>L','array<Layer,52>L')+(here/'geometry.cpp').read_text()
    for name,data in [('geometry',geometry),('base',m),('prefix',m.split('int main()')[0]+(here/'test.cpp').read_text())]:
        (p/(name+'.generated.cpp')).write_text(data)
        subprocess.run(['g++-13','-std=c++17','-g','-O1','-fsanitize=address,undefined','-no-pie','-fno-pie',name+'.generated.cpp','-o',name],cwd=p,check=True)
        with (p/(name+'.log')).open('w') as log:
            subprocess.run(['./'+name],cwd=p,stderr=log,check=True)
