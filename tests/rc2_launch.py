"""Offline launcher checks with synthetic credentials and simulated cgroup admission."""
from pathlib import Path
import tempfile,os,subprocess,sys
package=Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as td:
    t=Path(td)
    def exe(name,body):
        p=t/name
        p.write_text('#!/bin/bash\nset -eu\n'+body+'\n')
        p.chmod(0o700)
        return str(p)
    exe('python3','cat >/dev/null\nexit "$MOCK_ADMISSION"')
    sink=exe('dry-run','''[[ "$MG_OWNER_MIB" == "$EXPECTED" && "$MG_OWNER_RECLAIM" == 1 && "$MG_RECLAIM7" == 1 && "$MG_RESUME7" == 1 && "$MG_PARK_MIB" == 0 && "$MG_SHARED_SNAP" == 0 ]]
[[ "$MG_TOK_MIB" == 8 && "$MG_BOUNDARY" == 4 && "$*" == *"-c 917504 "* ]]
echo pass''')
    key=t/'mock'
    key.write_text('synthetic')
    for name in ['candidate.sh','owner-park.sh']:
        for value,admit,expect in [(None,0,'3072'),('1024',0,'1024'),('800',0,'800'),('0',0,'0'),(None,1,'0'),('1280',0,'1280'),('1536',0,'1536'),('2048',0,'2048'),('2560',0,'2560'),('3072',0,'3072'),('3072',1,'0'),('3073',0,None)]:
            env=dict(PATH=td+':/usr/bin:/bin',MG_RUNTIME=td,MG_API_KEY_FILE=str(key),MG_PRIVATE_DIGEST=str(key),MODEL_DIR=td,SERVE_PYTHON=sink,LOOPBACK_PORT='18888',MOCK_ADMISSION=str(admit),EXPECTED=expect or 'invalid')
            if value is not None:env['MG_OWNER_MIB']=value
            r=subprocess.run([package/name],env=env,text=True,capture_output=True)
            if expect is None:assert r.returncode and 'Choose an approved parking capacity' in r.stderr
            else:assert r.returncode==0 and r.stdout.strip()=='pass',(name,value,r)
print('24 offline launch tests passed')
