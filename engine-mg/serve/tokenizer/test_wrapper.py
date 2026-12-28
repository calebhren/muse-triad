"""Run only the Tok class and text path extracted from user-supplied wrapper copies."""
import ast, os, subprocess, sys, threading
from types import SimpleNamespace
from pathlib import Path

def test(source, binary, model):
    tree=ast.parse(source)
    funcs={'Tok','prompt_ids'}
    tree.body=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in funcs]
    assert len(tree.body)==2
    scope=dict(threading=threading,os=os,subprocess=subprocess,A=SimpleNamespace(tok=binary,model=model))
    exec(compile(tree,'wrapper','exec'),scope)
    tok=scope['TOK']=scope['Tok']()
    cases=['', 'hello', 'a\x00b', '😀<|eot_id|>Welcome', 'raw o=2\ntext']
    for text in cases:
        baseline=tok.ids(text,True)
        for owner in (1,2,1,0,-1,True,' o=1'):
            assert scope['prompt_ids'](text,[],owner)==(baseline,None,None)
    assert 'M5N_TOK_CACHE_MIB="0"' in source
    tok.p.stdin.close()
    assert tok.p.wait(timeout=3)==0
    print('PASS',Path(binary).name,'owner + untagged text wrapper')

if __name__=='__main__':
    if len(sys.argv)<4:
        raise SystemExit('test_wrapper.py MODEL.gguf ORIGINAL_TOKENIZER WRAPPER.py ...')
    os.environ.update(MG_TOK_MIB='8',MG_TOK_STATS='1',MG_TOK_CHECK='1')
    for name in sys.argv[3:]:
        for binary in (sys.argv[2],'./muse_tok'):
            test(Path(name).read_text(),binary,sys.argv[1])
