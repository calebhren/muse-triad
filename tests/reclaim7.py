"""Check page advice on synthetic, unaligned GGUF tensors and a still-live mapping."""
import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


class Upload(unittest.TestCase):
    def test_reclaim(self):
        src = Path(__file__).resolve().parents[1] / "engine-mg/src"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensor = b"blk.0.ffn_down.weight"
            header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(tensor))
            header += tensor + struct.pack("<IQIQ", 1, 524293, 0, 0)
            data = bytes((i % 251 for i in range(524293 * 4)))
            path = root / "test.gguf"
            path.write_bytes(header + bytes(-len(header) % 32) + data)
            original = hashlib.sha256(path.read_bytes()).digest()
            (root / "test.cpp").write_text(r"""
#include "gguf_min.hpp"
#include <cassert>
#include <vector>
#include <thread>
#include <atomic>
int main() {
    q4e::GgufMin g("test.gguf");
    auto& t=g.t("blk.0.ffn_down.weight");
    assert(t.nbytes==524293*4);
    std::atomic<unsigned> finished{0};
    auto read=[&]{
        for(size_t i=0;i<t.nbytes;++i)assert(t.data[i]==i%251);
        if(finished.fetch_add(1,std::memory_order_acq_rel)==2) g.release_upload7(t);
    };
    std::thread a(read),b(read),c(read);
    a.join();b.join();c.join();
    assert(finished.load()==3);
    g.release_upload7(t);
    q4e::GTensor missing{};
    g.release_upload7(missing);
    for(size_t i=0;i<t.nbytes;++i)assert(t.data[i]==i%251);
}
""")
            subprocess.run(["g++-13","-std=c++17","-pthread","-O1","-fsanitize=address,undefined",
                            "-no-pie","-I",str(src),"test.cpp",str(src/"gguf_min.cpp"),"-o","check"],
                           cwd=root,check=True)
            subprocess.run(["./check"],cwd=root,check=True)
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(),original)


if __name__ == "__main__":
    unittest.main()
