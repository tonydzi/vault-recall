"""Model-free stdio regressions. Run with python test_stdio.py."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import vault_recall as vr

HERE = Path(__file__).resolve().parent
QUERY = "когда поливать томаты"
SNIPPET = "测试笔记"


class FixtureIndex:
    def search(self, query, n, scope=None):
        return [{"rank": 1, "title": "Fixture", "path": "fixture.md", "date": "2026-06-01",
                 "snippet": f"{SNIPPET}: {query}", "score": 1.0}]


class StdioTests(unittest.TestCase):
    def setUp(self):
        self.env = os.environ.copy()
        self.env.pop("VAULT_RECALL_TOKEN", None)
        self.env.update(PYTHONUTF8="0", PYTHONIOENCODING="cp1252")

    def test_mcp_uses_utf8_in_both_directions(self):
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "recall", "arguments": {"query": QUERY}}}
        wire = (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
        with vr.ThreadingHTTPServer(("127.0.0.1", 0), vr.make_handler(FixtureIndex(), None)) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                result = subprocess.run(
                    [sys.executable, "vault_recall.py", "mcp", ".", "--url", url],
                    cwd=HERE, env=self.env, input=wire, capture_output=True, timeout=15,
                )
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(result.returncode, 0, result.stderr)
        reply = json.loads(result.stdout.decode("utf-8"))
        self.assertEqual(reply["id"], request["id"])
        self.assertFalse(reply["result"]["isError"], reply)
        self.assertIn(f"{SNIPPET}: {QUERY}", reply["result"]["content"][0]["text"])

    def test_ask_redirects_utf8_text_and_json(self):
        cli = (
            "from test_stdio import FixtureIndex; import vault_recall as vr; "
            "vr.Index = lambda *args: FixtureIndex(); vr.main()"
        )
        for options in ([], ["--json"]):
            with self.subTest(options=options), tempfile.TemporaryFile() as output:
                result = subprocess.run(
                    [sys.executable, "-c", cli, "ask", ".", QUERY, *options],
                    cwd=HERE, env=self.env, stdout=output, stderr=subprocess.PIPE, timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                output.seek(0)
                text = output.read().decode("utf-8")
                if options:
                    self.assertEqual(json.loads(text)[0]["snippet"], f"{SNIPPET}: {QUERY}")
                else:
                    self.assertIn(f"{SNIPPET}: {QUERY}", text)


if __name__ == "__main__":
    unittest.main()
