"""Exercise the production launcher chain with a stub worker and no GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReleaseProfile(unittest.TestCase):
    def test_verified_profile_ignores_debug_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            for name in ("flow-auto", "burst-eval", "burst-auto"):
                shutil.copyfile(ROOT / "release" / name, work / name)
                (work / name).chmod(0o700)
            worker = work / "burstflow"
            worker.write_text("""#!/bin/bash
set -eu
[[ "$MG_EXPERIMENT19" == 2 && "$MG_PAIR" == 1 ]]
[[ -z "${MG_NO_SHORT8+x}${MG_TRACE19+x}${MG_TREE_CHECK+x}${FLOW_SCHEDULE+x}" ]]
[[ "$#" == 2 && "$1" == "-c" && "$2" == "917504" ]]
""")
            worker.chmod(0o700)
            env = {k: "1" for k in ("MG_NO_SHORT8", "MG_TRACE19", "MG_TREE_CHECK",
                                    "FLOW_SCHEDULE", "MG_EXPERIMENT19")}
            env["PATH"] = os.defpath
            subprocess.run([work / "flow-auto", "-c", "917504"], env=env, check=True)
