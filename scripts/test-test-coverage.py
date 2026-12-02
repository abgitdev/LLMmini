import json
from pathlib import Path
import unittest

from test_coverage import coverage, markdown


class CoverageTests(unittest.TestCase):
    def case(self, identity="Demo/testPhysical()", result="Skipped"):
        return {"nodeType": "Test Case", "nodeIdentifier": identity, "result": result,
                "children": [{"nodeType": "Skip Message", "name": "Fixture unavailable"}]}

    def report(self, nodes, skipped=1, catalog=()):
        return coverage({"passedTests": 7, "failedTests": 0, "skippedTests": skipped},
                        {"testNodes": [{"children": nodes}]}, catalog)

    def testCountsOnlySkippedCasesNotMessagesInsidePassedCases(self):
        report = self.report([self.case(), self.case("Demo/testPassed()", "Passed")])
        self.assertEqual(report["skipped"], 1)
        self.assertEqual(report["capabilities"][0]["reasons"], ["Fixture unavailable"])

    def testUnknownCaseIsVisibleAndNeverInventsAnOptIn(self):
        report = self.report([self.case()])
        self.assertEqual(report["unmapped"], 1)
        text = markdown(report, "run.xcresult")
        self.assertIn("Unmapped", text)
        self.assertIn("Unknown; inspect", text)
        self.assertNotIn("=1", text)

    def testMismatchRejectsIncompleteTree(self):
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            self.report([], skipped=101)

    def testExactMappingKeepsNonBooleanActivationAndActualReason(self):
        entry = {"test": "Demo/testPhysical", "capability": "Store migration",
                 "activation": "STORE=<disposable copy>", "source": "Tests.swift"}
        report = self.report([self.case()], catalog=[entry])
        self.assertEqual(report["unmapped"], 0)
        text = markdown(report, "run.xcresult")
        for expected in ("Store migration", "STORE=<disposable copy>"):
            self.assertIn(expected, text)
        self.assertEqual(report["capabilities"][0]["reasons"], ["Fixture unavailable"])
        self.assertNotIn("STORE=1", text)

    def testHumanReportGroupsSharedSelectorsWithoutListingRawTestNames(self):
        catalog = [{"test": "Demo/" + method, "capability": "Native windows", "activation": "UI=1",
                    "source": "Tests.swift"} for method in ("testOne", "testTwo")]
        report = self.report([self.case("Demo/testOne()"), self.case("Demo/testTwo()")], 2, catalog)
        text = markdown(report, "run.xcresult")
        self.assertEqual(text.count("UI=1"), 1)
        self.assertIn("(2 skipped)", text)
        self.assertNotIn("Demo/testOne", text)

    def testDuplicateMappingRejected(self):
        entry = {"test": "Demo/testPhysical"}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.report([], 0, [entry, entry])

    def testNoSkipsDoesNotClaimBroaderAcceptance(self):
        self.assertIn("outside this selection", markdown(self.report([], 0), "run.xcresult"))

    def testCatalogNamesExistingMethodsAndKeepsMissingPackagePrerequisites(self):
        root = Path(__file__).resolve().parent.parent
        catalog = json.loads((root / "scripts/test-capabilities.json").read_text())
        self.assertEqual(len(catalog), len({r["test"] for r in catalog}))
        for entry in catalog:
            cls, method = entry["test"].split("/")
            source = (root / entry["source"]).read_text()
            self.assertIn("class " + cls, source)
            self.assertIn("func " + method + "(", source)
            if cls == "ModelPackageProbeTests":
                self.assertIn("No opt-in switch", entry["activation"])


if __name__ == "__main__":
    unittest.main()
