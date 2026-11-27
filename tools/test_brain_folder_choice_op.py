"""The host's folder preview operation and the folder choice on brain_folder_add (Brain 0.2.8): listed, typed and bounded
before the Brain module sees them; the folder must be one the user picked."""
import tempfile
import unittest
from pathlib import Path

import brain_host_abi as h


class BrainFolderChoiceOps(unittest.TestCase):
    def test_listed_and_checked(self):
        self.assertIn('brain_folder_preview', h.OPS)
        with tempfile.TemporaryDirectory() as d:
            picked = {Path(d).resolve()}
            h.frame_data('brain_folder_preview', {'path': d}, picked)
            for ok in ({'path': d}, {'path': d, 'types': ['.java', '.md'], 'exclude': ['src/test']}, {'path': d, 'types': None, 'exclude': None}):
                h.frame_data('brain_folder_add', dict(ok), picked)
            for bad in ({'path': d, 'types': '.java'}, {'path': d, 'types': [1]}, {'path': d, 'exclude': ['x' * 401]},
                        {'path': d, 'types': ['.md'] * 401}, {'path': d, 'colour': 'red'}):
                with self.assertRaises(h.HostError):
                    h.frame_data('brain_folder_add', dict(bad), picked)
            with self.assertRaises(h.HostError):
                h.frame_data('brain_folder_preview', {'path': d}, set())    # a folder the user did not pick


if __name__ == '__main__':
    unittest.main()
