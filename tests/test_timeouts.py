"""The test watchdog must kill a stalled child and retain its last checkpoint."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from tools.test_timeout import run

class TimeoutTests(unittest.TestCase):
    def test_stalled_child_is_killed_and_checkpoint_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            progress=Path(folder)/'progress.json';started=time.monotonic()
            with self.assertRaises(RuntimeError):
                run([sys.executable,'-u','-c','import time; print("stage=pcg iteration=17 residual=0.002", flush=True); time.sleep(10)'],progress=progress,seconds=0.3,audit_path=Path(folder)/"audit.json")
            state=json.loads(progress.read_text());self.assertEqual(state['state'],'timed_out')
            self.assertIn('iteration=17',state['last_output']);self.assertEqual(json.loads((Path(folder)/'audit.json').read_text())['state'],'timed_out');self.assertLess(time.monotonic()-started,2)
    def test_no_caller_can_raise_the_test_limit_above_one_minute(self):
        with self.assertRaises(ValueError):run([sys.executable,'-c','pass'],seconds=61)

if __name__=='__main__':unittest.main()
