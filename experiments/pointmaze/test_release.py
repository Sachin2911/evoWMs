import tempfile
import unittest
from pathlib import Path

from experiments.pointmaze.release import pack, relative, retrieve, unpack


class ReleaseTest(unittest.TestCase):
    def test_pinned_round_trip_and_corrupt_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"case.json").write_text("[]\n")
            archive = root/"case.tar"
            rows = pack(root, ["case.json"], archive)
            unpack(archive, rows, root/"fresh")
            self.assertEqual((root/"fresh/case.json").read_bytes(), b"[]\n")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                unpack(archive, [dict(rows[0], sha256="0"*64)], root/"bad")

    def test_reject_mutable_revision_and_used_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError,"full Hub revision"):
                retrieve({"revision":"main"},root)
            (root/"leftover").touch()
            with self.assertRaisesRegex(ValueError,"empty destination"):
                unpack(root/"case.tar", [], root)

    def test_archive_paths(self):
        for value in ["", "../model", ".git/config", "/model", "a//b", "a/./c"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                relative(value)
