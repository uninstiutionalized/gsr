from pathlib import Path
import unittest

from splits.clean500 import LIST, key, resolve
from probes.protocol import TASKS


class CleanSelection(unittest.TestCase):
    def test_inventory(self):
        names = LIST.read_text().splitlines()
        self.assertEqual(len(names), TASKS["acoustic"]["train"])
        self.assertEqual(len(set(map(key, names))), len(names))
        self.assertTrue(all(Path(n).name == n and n.endswith((".wav", ".flac")) for n in names))

    def test_resolution(self):
        names = ["a.wav", "b.flac"]
        paths = [Path("/new/b.flac"), Path("/moved/a.wav")]
        self.assertEqual(resolve(paths, names), paths[::-1])
        for bad in [paths[:1], paths + ["other/a.wav"], paths + ["other/A.flac"]]:
            with self.assertRaises(ValueError):
                resolve(bad, names)
