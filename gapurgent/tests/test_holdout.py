"""Verify the pinned test inventory and the legacy-manifest guard."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from loaders.holdout import is_reserved, reserved
from splits.draw import isolated_wham


class HoldoutTests(unittest.TestCase):
    def test_inventory(self):
        rows = reserved()
        self.assertEqual(Counter(s for _, s, _ in rows),
                         {"dns": 547, "wham": 155, "fsd": 298, "rir": 100})
        for kind, source, path in rows:
            self.assertFalse(Path(path).is_absolute())
            self.assertNotIn("..", Path(path).parts)
            self.assertTrue(is_reserved(kind, source, "/other/mount/" + path))
            self.assertTrue(is_reserved(kind, source, path))
            if kind == "rir":
                other_room = str(Path(path).parent.parent / "other" / Path(path).name)
                self.assertFalse(is_reserved(kind, source, other_room))

    def test_wham_intervals(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "metadata.csv"
            path.write_text("noise_file,start_sample_16k,end_sample_16k,utterance_id\n"
                            "x,0,10,a\nx,1,3,b\nx,5,6,c\nx,10,12,d\ny,0,2,e\n")
            self.assertEqual(set(isolated_wham(path)), {"d", "e"})

    def test_catalog_rejects_reserved_files(self):
        from loaders.pipeline import catalog

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "legacy.tsv"
            with path.open("w") as f:
                f.write("speech\tears\tclip.wav\nnoise\tdns\tok.wav\n")
                for kind, source, relative in reserved():
                    print(kind, source, "/datasets/" + relative, sep="\t", file=f)
            speech, assets = catalog(path, None)
            self.assertEqual(speech, ["clip.wav"])
            self.assertEqual(assets, {("noise", "dns"): ["ok.wav"]})
