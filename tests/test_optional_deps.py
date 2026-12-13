"""G11: the package and every v0.8.0 script import without the Tier 3 extras (OpenCV, Sionna, Mitsuba,
Dr.Jit, huggingface_hub), which are imported only inside the functions that need them."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = ["cv2", "sionna", "mitsuba", "drjit", "huggingface_hub", "cryptography"]

PROBE = r'''
import importlib, importlib.abc, pkgutil, runpy, sys
BLOCKED = set(%r)
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError("blocked optional dependency: " + name)
sys.meta_path.insert(0, Block())
sys.path.insert(0, %r)
import droneisac
for m in pkgutil.iter_modules(droneisac.__path__):
    importlib.import_module("droneisac." + m.name)
for s in %r:
    sys.argv = [s]
    runpy.run_path(s, run_name="not_main")
print("ok")
'''


def test_imports_without_tier3_extras():
    scripts = sorted(str(p) for p in (ROOT / "scripts").glob("*.py"))
    code = PROBE % (BLOCKED, str(ROOT), scripts)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
