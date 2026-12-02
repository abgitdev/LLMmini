#!/usr/bin/env python3
"""Owner-store safety tests using disposable SQLite fixtures only."""
import json
from pathlib import Path
import plistlib
import sqlite3
import tempfile
import unittest

from runtime_safety import (DEVELOPMENT_BUNDLE_ID, OWNER_BUNDLE_ID, owner_store_counts,
                            protect_owner_store, require_development_bundle,
                            require_development_test_command)


class OwnerStoreGuardTests(unittest.TestCase):
    def test_neutral_production_and_development_identifiers(self):
        self.assertEqual(OWNER_BUNDLE_ID, "io.github.abgitdev.llmmini")
        self.assertEqual(DEVELOPMENT_BUNDLE_ID, OWNER_BUNDLE_ID + ".dev")

    def test_absent_fresh_production_store_stays_absent_without_being_created(self):
        missing = self.root / "fresh-install/Chats.store"
        receipt = self.root / "absent-receipt.json"
        with protect_owner_store(receipt, missing) as record:
            self.assertEqual(record["before"], {"exists": False})
        self.assertTrue(record["unchanged"])
        self.assertEqual(record["after"], {"exists": False})
        self.assertFalse(missing.exists())

    def test_development_child_cannot_create_a_previously_absent_production_store(self):
        missing = self.root / "fresh.store"
        with self.assertRaisesRegex(RuntimeError, "could not be checked after"):
            with protect_owner_store(path=missing):
                missing.write_bytes(b"unexpected production write")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = self.root / "Chats.store"
        with sqlite3.connect(self.store) as database:
            database.executescript("CREATE TABLE ZCHATTHREAD (id INTEGER);"
                                   "CREATE TABLE ZSTOREDMESSAGE (id INTEGER);"
                                   "INSERT INTO ZCHATTHREAD VALUES (1);"
                                   "INSERT INTO ZSTOREDMESSAGE VALUES (1), (2);")

    def test_readonly_counts_and_unchanged_receipt(self):
        original = self.store.read_bytes()
        receipt = self.root / "counts.json"
        with protect_owner_store(receipt, self.store) as record:
            self.assertEqual(record["before"], {"threads": 1, "messages": 2})
        self.assertTrue(record["unchanged"])
        self.assertEqual(json.loads(receipt.read_text()), record)
        self.assertEqual(self.store.read_bytes(), original)

    def test_missing_database_is_never_created(self):
        missing = self.root / "missing.store"
        with self.assertRaisesRegex(RuntimeError, "cannot read existing store"):
            owner_store_counts(missing)
        self.assertFalse(missing.exists())

    def test_wal_rows_are_counted(self):
        with sqlite3.connect(self.store) as database:
            database.execute("PRAGMA journal_mode=WAL")
            database.execute("INSERT INTO ZSTOREDMESSAGE VALUES (3)")
            database.commit()
            self.assertEqual(owner_store_counts(self.store)["messages"], 3)

    def test_changed_counts_raise_stop_even_when_child_fails(self):
        receipt = self.root / "counts.json"
        with self.assertRaisesRegex(RuntimeError, "STOP: owner chat store changed"):
            with protect_owner_store(receipt, self.store):
                with sqlite3.connect(self.store) as database:
                    database.execute("DELETE FROM ZCHATTHREAD")
                raise ValueError("child failed")
        self.assertFalse(json.loads(receipt.read_text())["unchanged"])

    def test_owner_activity_may_increase_counts(self):
        with protect_owner_store(path=self.store) as record:
            with sqlite3.connect(self.store) as database:
                database.execute("INSERT INTO ZCHATTHREAD VALUES (2)")
                database.execute("INSERT INTO ZSTOREDMESSAGE VALUES (3)")
        self.assertTrue(record["nondecreasing"])
        self.assertFalse(record["unchanged"])

    def test_unreadable_after_run_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "could not be checked after"):
            with protect_owner_store(path=self.store):
                self.store.unlink()

    def test_child_error_propagates_after_unchanged_check(self):
        with self.assertRaisesRegex(ValueError, "child failed"):
            with protect_owner_store(path=self.store) as record:
                raise ValueError("child failed")
        self.assertTrue(record["unchanged"])

    def test_owner_identity_and_unchecked_test_host_are_refused(self):
        app = self.root / "Fixture.app"
        info = app / "Contents/Info.plist"
        info.parent.mkdir(parents=True)
        for bundle_id in (OWNER_BUNDLE_ID, "wrong.identity", DEVELOPMENT_BUNDLE_ID):
            info.write_bytes(plistlib.dumps({"CFBundleIdentifier": bundle_id}))
            if bundle_id == DEVELOPMENT_BUNDLE_ID:
                self.assertEqual(require_development_bundle(app), bundle_id)
            else:
                with self.assertRaisesRegex(RuntimeError, "Refusing application identity"):
                    require_development_bundle(app)
        require_development_test_command(["nice", "-n", "10", "xcodebuild", "test",
                                          "PRODUCT_BUNDLE_IDENTIFIER=" + DEVELOPMENT_BUNDLE_ID])
        for arguments in ([], ["PRODUCT_BUNDLE_IDENTIFIER=" + OWNER_BUNDLE_ID],
                          ["PRODUCT_BUNDLE_IDENTIFIER=" + DEVELOPMENT_BUNDLE_ID] * 2):
            with self.assertRaisesRegex(RuntimeError, "exactly one distinct"):
                require_development_test_command(["xcodebuild", "test", *arguments])
        with self.assertRaisesRegex(RuntimeError, "unchecked prebuilt"):
            require_development_test_command(["xcodebuild", "test-without-building",
                                             "PRODUCT_BUNDLE_IDENTIFIER=" + DEVELOPMENT_BUNDLE_ID])


if __name__ == "__main__":
    unittest.main()
