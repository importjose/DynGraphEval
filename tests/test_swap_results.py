import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts import fetch_swap_results as f
from scripts.wiki_swap import metrics


class ResultTest(unittest.TestCase):
    def test_digest_and_reordering(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            dest = base/'reports/swap/uci-0'
            dest.mkdir(parents=True)
            p = np.random.default_rng(12).integers(0,3,(6,2,20,14),dtype=np.uint8)
            path = dest/'0000002.npz'
            np.savez(path,cells=['A0','C0','A1','C1','A2','C2'],
                     events=[0,1],src=[9,9],known=[True,True],repeat=[False,True],
                     penalties=p,popularity=p[0])
            sha = hashlib.sha256(hashlib.sha256(path.read_bytes()).hexdigest().encode()).hexdigest()
            (base/'full-uci-22-0-22.log').write_text(
                f'uci 0 mismatches of 600\nPilot lists and ranks reproduced\nFULL PASS uci 0 discoveries 1 returns 1 {sha}\n')
            got = f.collect(base,'uci','22',(2,1,1,1))
            for i in range(2):
                expected = metrics(p[[0,2,4,1,3,5,0,0,0],i].reshape(3,3,20,14),bool(i))
                np.testing.assert_allclose(got['sums'][i],list(expected.values()))
            with path.open('ab') as file:
                file.write(b'changed')
            with self.assertRaisesRegex(ValueError,'digest'):
                f.collect(base,'uci','22',(2,1,1,1))
