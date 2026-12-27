"""Offline regression: no model, microphone, private corpus, credentials or network."""
import importlib.util
import sys
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.request
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

spec = importlib.util.spec_from_file_location('sigma_live', Path(__file__).resolve().parents[1] / 'scripts' / 'run_sigma_live.py')
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)

class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        self.server.payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.end_headers()
        for event in (
            {'choices':[{'delta':{'content':'Texte partiel,'}}]},
            {'choices':[{'delta':{},'finish_reason':'length'}]},
        ):
            self.wfile.write(b'data: '+json.dumps(event).encode()+b'\n\n')
        self.wfile.write(b'data: [DONE]\n\n')

def start(handler):
    server = ThreadingHTTPServer(('127.0.0.1',0),handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    return server

class LiveTests(unittest.TestCase):
    def test_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            m = live.DocumentMemory(Path(directory)/'db.sqlite')
            r = m.add({'name':'test.md','text':'La cohérence structurelle dynamique est une conjecture.'})
            self.assertFalse(r['duplicate'])
            self.assertTrue(m.add({'name':'test.md','text':'La cohérence structurelle dynamique est une conjecture.'})['duplicate'])
            self.assertEqual(len(m.status()['documents']),1)
            self.assertEqual(m.search('coherence structurelle')[0]['sha256'],r['sha256'])
            self.assertEqual(m.search('astronomie'),[])
            with self.assertRaises(live.LocalError):
                m.add({'name':'../test.md','text':'test'})
            self.assertEqual(m.delete({'sha256':r['sha256']})['documents'],[])
            self.assertEqual(m.search('cohérence'),[])
    def test_limits_and_source_context(self):
        self.assertEqual(live.LIMITS,{'live':220,'balanced':350,'deep':500})
        args={'question':'Qu’est-ce que la cohérence ?','history':[{'role':'user','content':'question'},{'role':'assistant','content':'réponse'}]}
        refs=[{'name':'test.md','text':'texte non vérifié'}]
        out=live.compact_messages(args,refs)
        self.assertEqual([x['role'] for x in out],['system','user','assistant','user'])
        self.assertIn('[D1]',out[-1]['content'])
        self.assertNotIn('[D1]',live.compact_messages(args)[-1]['content'])
    def test_end_reason_and_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            session=root/'sessions'/'001';session.mkdir(parents=True)
            (session/'local-api-key.txt').write_text('synthetic-key')
            upstream=start(Upstream)
            gateway=ThreadingHTTPServer(('127.0.0.1',0),live.Handler)
            gateway.services=live.Services(root,upstream.server_port,18761,None)
            threading.Thread(target=gateway.serve_forever,daemon=True).start()
            gateway.services.memory.add({'name':'test.md','text':'La cohérence structurelle est une hypothèse.'})
            try:
                def chat(use_memory,origin=None, use_corpus=False, use_archive=False):
                    headers={'Content-Type':'application/json'}
                    if origin: headers['Origin']=origin
                    req=urllib.request.Request('http://127.0.0.1:'+str(gateway.server_port)+'/api/chat',
                        data=json.dumps({'question':'Explique la cohérence structurelle.','use_memory':use_memory,'mode':'live','use_corpus':use_corpus,'use_archive':use_archive}).encode(),headers=headers)
                    with urllib.request.urlopen(req,timeout=10) as response:
                        return [json.loads(line) for line in response]
                from sigma_document_memory import build_plan,parse_source
                research=root/'research';research.mkdir()
                archive=root/'archive';archive.mkdir()
                (research/'science.md').write_text('cohérence structurelle et expérience', encoding='utf-8')
                (archive/'personnel.txt').write_text('cohérence structurelle et histoire personnelle', encoding='utf-8')
                gateway.services.corpus.apply(build_plan([parse_source(f'research:science={research}'),parse_source(f'archive:personnel={archive}')]))
                events=chat(False)
                self.assertEqual(events,[{'delta':'Texte partiel,'},{'done':True,'finish_reason':'length'}])
                self.assertNotIn('[D1]',upstream.payload['messages'][-1]['content'])
                events=chat(True)
                self.assertEqual(events[0]['sources'][0]['name'],'test.md')
                self.assertEqual(events[-1]['finish_reason'],'length')
                self.assertIn('[D1]',upstream.payload['messages'][-1]['content'])
                corpus_events=chat(False,use_corpus=True)
                self.assertEqual({r['scope'] for r in corpus_events[0]['sources']},{'research'})
                archive_events=chat(False,use_corpus=True,use_archive=True)
                self.assertEqual({r['scope'] for r in archive_events[0]['sources']},{'research','archive'})
                # An archive flag alone never enables corpus lookup.
                self.assertEqual(chat(False,use_archive=True)[0],{'delta':'Texte partiel,'})
                with self.assertRaises(urllib.error.HTTPError) as error: chat(False,'https://example.com')
                self.assertEqual(error.exception.code,403)
            finally:
                for server in (gateway,upstream): server.shutdown();server.server_close()
    def test_full_response_controls_present(self):
        for marker in ('id="readDialog"','Lire en entier','Continuer','finish_reason','id="useMemory"','max-height:none;min-height:150px;overflow:visible'):
            self.assertIn(marker,live.HTML)

if __name__=='__main__': unittest.main()
