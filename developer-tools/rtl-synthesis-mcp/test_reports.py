import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from reports import ROOT, INPUT_FILES, compare, inspect_experiment, report_hash


def sandbox(root):
    for name in (*INPUT_FILES, "evidence.json"):
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        sandbox(self.root)

    def edit_receipt(self, change):
        file = self.root / "evidence.json"
        obj = json.loads(file.read_text())
        change(obj)
        file.write_text(json.dumps(obj))

    def test_absent_snapshot(self):
        (self.root / "evidence.json").unlink()
        self.assertEqual(inspect_experiment(self.root,"operator")["status"], "missing")

    def test_modified_report(self):
        self.edit_receipt(lambda s: s["reports"]["operator"].update(creator="changed"))
        self.assertEqual(compare(self.root), {"status": "withheld", "inputs": {"operator": "invalid", "ripple": "fresh"}})

    def test_missing_variant(self):
        self.edit_receipt(lambda s: s["reports"].pop("ripple"))
        self.assertEqual(compare(self.root)["inputs"], {"operator": "fresh", "ripple": "missing"})

    def test_modified_synthesis_flow(self):
        with (self.root / "flow.ys").open("a") as file:
            file.write("\nopt_clean\n")
        self.assertEqual(compare(self.root)["inputs"], {"operator": "stale", "ripple": "stale"})

    def test_unverified_equivalence(self):
        self.edit_receipt(lambda s: s.update(proven_bits=8))
        self.assertEqual(compare(self.root)["status"], "withheld")

    def test_cell_type_delta_includes_types_present_in_either_report(self):
        def set_fixture_counts(receipt):
            for experiment, top, counts in (
                ("operator", "add_operator", {"A": 5, "B": 3}),
                ("ripple", "add_ripple", {"B": 3, "C": 1}),
            ):
                raw = receipt["reports"][experiment]
                raw["modules"]["\\" + top].update(num_cells_by_type=counts, num_cells=sum(counts.values()))
                receipt["report_sha256"][experiment] = report_hash(raw)

        self.edit_receipt(set_fixture_counts)
        delta = compare(self.root)
        self.assertEqual(delta["ripple_minus_operator_by_type"], {"A": -5, "B": 0, "C": 1})
        self.assertEqual(sum(delta["ripple_minus_operator_by_type"].values()), delta["ripple_minus_operator_cells"])

    @unittest.skipUnless(os.environ.get("YOSYS") or shutil.which("yosys"), "set YOSYS to run real synthesis")
    def test_bad_rtl_preserves_previous_receipt(self):
        for filename in ("capture.py", "reports.py"):
            shutil.copyfile(ROOT / filename, self.root / filename)
        rtl = self.root / "rtl/adders.v"
        old_evidence = (self.root / "evidence.json").read_bytes()
        rtl.write_text(rtl.read_text().replace("sum[8] = carry[8]", "sum[8] = ~carry[8]"))
        result = subprocess.run(
            [sys.executable, str(self.root / "capture.py"), "--yosys", os.environ.get("YOSYS", "yosys")],
            capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("equiv.ys", result.stderr)
        self.assertEqual(old_evidence, (self.root / "evidence.json").read_bytes())
        self.assertEqual(compare(self.root)["status"], "withheld")


class ProtocolTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_client_session(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sandbox(root)
            params = StdioServerParameters(command=sys.executable,
                args=[str(ROOT / "server.py"), "--root", str(root)])
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    self.assertEqual(init.serverInfo.name, "rtl-synthesis-reports")
                    listed = (await session.list_tools()).tools
                    self.assertEqual({t.name for t in listed}, {"inspect_synthesis", "compare_adders"})
                    self.assertTrue(all(t.annotations.readOnlyHint for t in listed))
                    res = await session.call_tool("inspect_synthesis", {"experiment": "operator"})
                    self.assertFalse(res.isError)
                    self.assertEqual(res.structuredContent["generic_cells"], 49)
                    delta = (await session.call_tool("compare_adders", {})).structuredContent
                    self.assertEqual((delta["ripple_minus_operator_cells"], delta["proven_output_bits"]), (-12, 9))
                    self.assertEqual(delta["ripple_minus_operator_by_type"], {"$_AND_": -8, "$_OR_": -4, "$_XOR_": 0})
                    invalid = await session.call_tool("inspect_synthesis", {"experiment": "../flow.ys"})
                    self.assertTrue(invalid.isError)
                    with (root / "rtl/adders.v").open("a") as src:
                        src.write("// changed input\n")
                    stale = (await session.call_tool("compare_adders", {})).structuredContent
                    self.assertEqual(stale["status"], "withheld")
                    self.assertNotIn("ripple_minus_operator_cells", stale)
                    self.assertNotIn("ripple_minus_operator_by_type", stale)
                    (root / "evidence.json").unlink()
                    missing = (await session.call_tool("inspect_synthesis", {"experiment": "ripple"})).structuredContent
                    self.assertEqual(missing["status"], "missing")


if __name__ == "__main__":
    unittest.main()
