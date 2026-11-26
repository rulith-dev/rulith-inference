"""The host's brain_network operation (Brain 0.2.4): listed, its fields typed and bounded before the Brain module sees them."""
import unittest

import brain_host_abi as h


class BrainNetworkOp(unittest.TestCase):
    def test_listed_and_checked(self):
        self.assertIn('brain_network', h.OPS)
        for ok in ({}, {'port': 8091}, {'port': 1024, 'lan': True, 'api_key': 'k' * 32}, {'api_key': None}, {'lan': False}):
            h.frame_data('brain_network', dict(ok), set())
        for bad in ({'port': 80}, {'port': 70000}, {'port': '8091'}, {'lan': 'yes'}, {'api_key': 'x' * 201}, {'host': '0.0.0.0'}):
            with self.assertRaises(h.HostError):
                h.frame_data('brain_network', dict(bad), set())


if __name__ == '__main__':
    unittest.main()
