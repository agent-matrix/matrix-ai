import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import httpx
from fastapi.testclient import TestClient
from matrix_knowledge import Knowledge

import index_docs
import server


class WidgetTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(tmp)/"test.db"
        self.enterContext(patch.dict(os.environ, MK_VECTOR_PROVIDER="sqlite",
                                     LANGFUSE_PUBLIC_KEY="", OLLABRIDGE_API_KEY="fixture"))
        self.enterContext(patch.object(server, "PATH", path))
        self.enterContext(patch.object(server, "MODEL", "test"))
        rows = [(repo, url, "Install the matrix-cli package" if repo.endswith("matrix-cli")
                 else "Documentation") for repo, _, url in index_docs.sources()]
        Knowledge(path).build(rows)
        client = httpx.AsyncClient
        self.enterContext(patch("server.httpx.AsyncClient", side_effect=lambda **kw:client(trust_env=False,**kw)))
        self.client = self.enterContext(TestClient(server.app))
        self.turn = {"query":"install package","session_id":"01010101-1234-4567-8123-0123456789ab"}

    def model(self, text):
        def reply(req):
            self.assertEqual(req.headers["Authorization"], "Bearer fixture")
            self.assertIn(b"matrix-cli", req.content)
            data = json.dumps({"choices":[{"delta":{"content":text}}]})
            return httpx.Response(200, text=f"data: {data}\n\ndata: [DONE]\n\n")
        stub = httpx.AsyncClient(transport=httpx.MockTransport(reply))
        self.enterContext(patch.object(server.app.state, "client", stub))

    def test_sse_and_metadata_only(self):
        self.model("Use pip [1]")
        sdk = MagicMock()
        lf = MagicMock()
        with patch.dict(sys.modules, langfuse=sdk), patch.object(server.app.state, "lf", lf):
            result = self.client.post("/v1/chat/stream", json=self.turn,
                                      headers={"Origin":server.ORIGIN})
        self.assertEqual(result.headers["access-control-allow-origin"], server.ORIGIN)
        frames = [s[6:] for s in result.text.splitlines() if s.startswith("data: ")]
        self.assertEqual(frames[-1], "[DONE]")
        self.assertEqual(json.loads(frames[0])["delta"], "Use pip [1]")
        final = json.loads(frames[-2])
        self.assertEqual(final["status"], "answered")
        self.assertIn("/matrix-cli/blob/", final["sources"][0])
        self.assertEqual(lf.start_as_current_observation.call_count, 3)
        sdk.propagate_attributes.assert_called_once()
        self.assertNotIn("install package", str(lf.mock_calls))
        self.assertNotIn("Use pip", str(lf.mock_calls))

    def test_citation_and_provider_failures(self):
        self.model("Incorrect [999]")
        self.assertEqual(self.client.post("/v1/chat",json=self.turn).json()["status"],"sources_only")
        with patch.object(server.app.state.client,"stream",side_effect=httpx.ReadTimeout("secret")):
            r = self.client.post("/v1/chat",json=self.turn)
            self.assertEqual(r.json()["status"], "sources_only")
            self.assertNotIn("secret",r.text)

    def test_offline(self):
        with patch.object(server,"MODEL",""):
            self.assertEqual(self.client.post("/v1/chat",json=self.turn).json()["status"],"search_only")
        self.turn["query"]="xxyyzzz"
        self.assertEqual(self.client.post("/v1/chat",json=self.turn).json()["status"],"miss")

    def test_limits(self):
        post = self.client.post
        self.assertEqual(post("/v1/chat",json=self.turn,headers={"Origin":"https://bad.test"}).status_code,403)
        self.assertEqual(post("/v1/chat",json={"query":"q"*9000}).status_code,413)
        self.assertEqual(post("/v1/chat",json=dict(self.turn,query=" ")).status_code,422)
        self.assertEqual(post("/v1/plan",json={}).status_code,404)
        for _ in range(15):
            r=post("/v1/chat",json={})
        self.assertEqual(r.status_code,429)

    def test_unsafe_source(self):
        row = dict(url="https://bad.test/README.md",body="untrusted")
        with patch.object(server.app.state.kb,"search",return_value=[row]):
            self.assertEqual(self.client.post("/v1/chat",json=self.turn).json()["sources"],[])
