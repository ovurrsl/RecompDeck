import os, signal, subprocess, sys, time, unittest, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py_modules"))
import compiler_pipeline as cp


def state(pid):
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return None


class TestCompileProcessAndLinkGates(unittest.TestCase):
    def test_killpg_freezes_tree(self):
        p = subprocess.Popen(["sh", "-c", "sleep 30 & sleep 30 & wait"], start_new_session=True)
        time.sleep(0.4)
        kids = [int(x) for x in subprocess.check_output(["pgrep", "-g", str(p.pid)]).split()]
        self.assertGreaterEqual(len(kids), 3)
        os.killpg(p.pid, signal.SIGSTOP); time.sleep(0.3)
        self.assertTrue(all(state(k) == "T" for k in kids))
        os.killpg(p.pid, signal.SIGCONT); time.sleep(0.3)
        self.assertTrue(all(state(k) != "T" for k in kids))
        os.killpg(p.pid, signal.SIGKILL); p.wait()

    def test_lto_gate(self):
        g = 16 * 1024 * 1024
        self.assertTrue(cp.lto_allowed(10, g))
        self.assertFalse(cp.lto_allowed(30, g))          # 60k funcs
        self.assertFalse(cp.lto_allowed(10, 4 * 1024 * 1024))

    def _so(self, body):
        d = tempfile.mkdtemp(); c = Path(d, "a.c"); c.write_text(body)
        so = Path(d, "a.so")
        subprocess.check_call(["gcc", "-shared", "-fPIC", str(c), "-o", str(so)])
        return so

    def test_symbol_audit(self):
        ok = self._so('#include <math.h>\n#include <string.h>\nvoid recomp_entry(void*p){memcpy(p,p,1);sin(1.0);}')
        self.assertEqual(cp.audit_undefined_symbols(ok), [])
        bad = self._so('void vkQueuePresentKHR(void);void SDL_Init(int);void recomp_entry(void){vkQueuePresentKHR();SDL_Init(0);}')
        self.assertEqual(sorted(cp.audit_undefined_symbols(bad)), ["SDL_Init", "vkQueuePresentKHR"])

if __name__ == "__main__":
    unittest.main()
