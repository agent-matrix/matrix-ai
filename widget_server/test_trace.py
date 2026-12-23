"""Test the installed Langfuse SDK against a loopback OTLP collector."""
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import os
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from matrix_knowledge import Knowledge

import index_docs
import server


@unittest.skipUnless(importlib.util.find_spec("langfuse"), "install the widget requirements")
class TraceTest(unittest.TestCase):
    def test_pipeline(self):
        received = []
        class Sink(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                if self.path == '/v1/chat/completions':
                    self.send_response(200)
                    self.send_header('Content-Type','text/event-stream')
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"fixture_answer [1]"}}]}\n\ndata: [DONE]\n\n')
                else:
                    if self.headers.get('Content-Encoding') == 'gzip':
                        body = gzip.decompress(body)
                    received.append(body)
                    self.send_response(200)
                    self.send_header('Content-Type','application/x-protobuf')
                    self.end_headers()

        httpd = ThreadingHTTPServer(('127.0.0.1', 0), Sink)
        self.addCleanup(httpd.server_close)
        Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.shutdown)
        url = f'http://127.0.0.1:{httpd.server_port}'
        self.enterContext(patch.dict(os.environ, MK_VECTOR_PROVIDER='sqlite',
            LANGFUSE_PUBLIC_KEY='pk-lf-local', LANGFUSE_SECRET_KEY='sk-lf-local',
            LANGFUSE_BASE_URL=url, LANGFUSE_HOST=url, OLLABRIDGE_API_KEY='local-only',
            INDEX_ON_START='0'))
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))/'index.db'
        Knowledge(path).build([(repo,link,'install fixture_secret_doc')
                               for repo,_,link in index_docs.sources()])
        with patch.object(server,'BASE',url+'/v1'), patch.object(server,'MODEL','fixture'), \
             patch.object(server,'PATH',path), TestClient(server.app) as client:
            response = client.post('/v1/chat',json={'query':'install fixture_secret_question',
                'session_id':'01010101-1234-4567-8123-0123456789ab'})
            self.assertEqual(response.json()['status'],'answered')
        captured = b''.join(received)
        for tag in [b'matrix-chat', b'matrix-knowledge', b'ollabridge', b'agent-matrix-web']:
            self.assertIn(tag, captured)
        for private in [b'fixture_secret_doc', b'fixture_secret_question', b'fixture_answer']:
            self.assertNotIn(private, captured)
