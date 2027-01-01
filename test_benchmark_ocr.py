import unittest
from benchmark_ocr import contains, distance, fixture, ORDER


class OCRMetricsTests(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(distance("", "abc"), 3)
        self.assertEqual(distance("kitten", "sitting"), 3)
        self.assertEqual(distance(["one", "two"], ["one", "ten"]), 1)

    def test_exact_fields(self):
        self.assertTrue(contains("Invoice 4821.", "4821"))
        self.assertFalse(contains("Invoice 14821", "4821"))
        self.assertFalse(contains("$1,275.001", "$1,275.00"))

    def test_formats(self):
        for name, magic in (("order.jpg", b"\xff\xd8"), ("invoice.png", b"\x89PNG"), ("scan.pdf", b"%PDF")):
            self.assertTrue(fixture(name, [ORDER]).startswith(magic))
