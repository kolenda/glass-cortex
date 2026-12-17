import struct
import unittest
from tools.model import check_tokenizer, check_weights


class LayoutTests(unittest.TestCase):
    def test_weights(self):
        # Synthetic legacy layout, tied projection, no inference.
        blob = struct.pack("<7i", 64, 172, 5, 8, 4, 512, 512) + bytes(264128 * 4)
        check_weights(blob)
        for bad in (b"", blob[:-4], blob + b"x", bytes(len(blob))):
            with self.assertRaises(ValueError):
                check_weights(bad)

    def test_tokenizer(self):
        blob = struct.pack("<I", 1) + struct.pack("<fIc", 1, 1, b"x") * 512
        check_tokenizer(blob)
        for bad in (b"", blob[:-1], blob + b"x", bytes(len(blob))):
            with self.assertRaises(ValueError):
                check_tokenizer(bad)
