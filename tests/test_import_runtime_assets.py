import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from import_runtime_assets import import_assets


class RuntimeAssetImportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.root = self.directory / "application"
        self.root.mkdir()
        self.source = self.directory / "authorized_source"
        self.source.mkdir()
        self.asset = "models/example.onnx"
        self.payload = b"integrity-test-fixture; not a trained model"
        self.write_manifest(self.asset)

    def write_manifest(self, asset):
        manifest = {"assets": {asset: {"sha256": hashlib.sha256(self.payload).hexdigest(),
                                       "bytes": len(self.payload)}}}
        (self.root / "runtime_assets.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def write_source(self, content):
        path = self.source / self.asset
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def test_local_import_is_verified_and_repeatable(self):
        self.write_source(self.payload)
        self.assertEqual(import_assets(self.root, self.source)[0]["status"], "imported_verified")
        self.assertEqual((self.root / self.asset).read_bytes(), self.payload)
        self.assertEqual(import_assets(self.root, self.source)[0]["status"], "already_verified")

    def test_corrupted_source_never_becomes_a_runtime_model(self):
        self.write_source(b"corrupted or different checkpoint")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            import_assets(self.root, self.source)
        self.assertFalse((self.root / self.asset).exists())

    def test_existing_different_model_is_preserved(self):
        self.write_source(self.payload)
        destination = self.root / self.asset
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"user model")
        with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
            import_assets(self.root, self.source)
        self.assertEqual(destination.read_bytes(), b"user model")

    def test_archive_only_imports_manifest_assets(self):
        archive = self.directory / "authorized.zip"
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr("Mimik_Studio/" + self.asset, self.payload)
            output.writestr("../outside.txt", b"unlisted entry")
            output.writestr("Mimik_Studio/user_settings/private.json", b"unlisted settings")
        import_assets(self.root, archive)
        self.assertEqual((self.root / self.asset).read_bytes(), self.payload)
        self.assertFalse((self.directory / "outside.txt").exists())
        self.assertFalse((self.root / "user_settings").exists())

    def test_manifest_cannot_escape_application_directory(self):
        self.write_manifest("../outside.onnx")
        with self.assertRaisesRegex(ValueError, "Unsafe runtime asset path"):
            import_assets(self.root, self.source)
        self.assertFalse((self.directory / "outside.onnx").exists())
