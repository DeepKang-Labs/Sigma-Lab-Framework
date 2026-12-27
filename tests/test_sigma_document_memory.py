"""Corpus verification with synthetic files; no private PC data or external services."""
from pathlib import Path
import tempfile
import unittest
import json
import sys
import zipfile
import os

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from sigma_document_memory import Corpus, build_plan, parse_source, summary

class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.base=Path(self.temp.name)
        self.research=self.base/'labs';self.research.mkdir()
        self.archive=self.base/'history';self.archive.mkdir()
        self.corpus=Corpus(self.base/'memory'/'index.sqlite')
    def tearDown(self): self.temp.cleanup()
    def plan(self,**kwargs):
        return build_plan([parse_source(f'research:labs={self.research}'),parse_source(f'archive:history={self.archive}')],**kwargs)
    def test_metadata_only_and_research_scope(self):
        (self.research/'readme.md').write_text('La cohérence structurelle dynamique est étudiée expérimentalement.',encoding='utf-8')
        (self.archive/'conversations.txt').write_text('Archives personnelles sur la cohérence structurelle dynamique.',encoding='utf-8')
        plan=self.plan()
        self.assertNotIn('expérimentalement',json.dumps(plan))
        self.assertEqual(summary(plan)['files'],2)
        self.assertFalse(self.corpus.path.exists())
        self.assertEqual(self.corpus.apply(plan)['indexed'],2)
        self.assertEqual(self.corpus.status()['files'],2)
        results=self.corpus.search('coherence structurelle')
        self.assertEqual({r['scope'] for r in results},{'research'})
        self.assertEqual({r['scope'] for r in self.corpus.search('coherence structurelle',include_archive=True)},{'research','archive'})
        self.assertEqual(len(results[0]['sha256']),64)
        self.assertEqual(results[0]['path'],'readme.md')
        self.assertEqual(self.corpus.apply(plan)['unchanged'],2)
    def test_secrets_and_offline_scope(self):
        (self.research/'api-key.txt').write_text('sensitive',encoding='utf-8')
        (self.research/'report.md').write_text('api_key = sk-proj-12345678901234567890123456',encoding='utf-8')
        (self.research/'.env').write_text('secret=whatever',encoding='utf-8')
        (self.research/'.git').mkdir()
        (self.research/'.git'/'config.txt').write_text('not a source')
        plan=self.plan()
        self.assertEqual(plan['files'],1)
        res=self.corpus.apply(plan)
        self.assertEqual(res['skipped'],1)
        self.assertEqual(self.corpus.status()['files'],0)
    def test_change_requires_new_plan_and_removes_stale(self):
        f=self.research/'report.txt';f.write_text('causalité ancienne',encoding='utf-8')
        plan=self.plan();self.corpus.apply(plan)
        f.write_text('persistance nouvelle démontrée par un exemple hypothétique',encoding='utf-8')
        self.assertEqual(self.corpus.apply(plan)['skipped'],1)
        self.assertEqual(self.corpus.search('ancienne'),[])
        self.assertEqual(self.corpus.apply(self.plan())['indexed'],1)
        self.assertTrue(self.corpus.search('persistance'))
    def test_forget_and_relabel_blocked(self):
        (self.archive/'historic.txt').write_text('concept spécifique',encoding='utf-8')
        self.corpus.apply(self.plan())
        with self.assertRaises(ValueError):
            self.corpus.apply(build_plan([parse_source(f'research:history={self.archive}')]))
        self.assertEqual(self.corpus.forget('history')['removed'],1)
        self.assertEqual(self.corpus.search('spécifique',include_archive=True),[])
    def test_symlink_traversal_and_disk_root(self):
        outside=self.base/'outside.txt';outside.write_text('un document hors périmètre')
        try: (self.research/'link.txt').symlink_to(outside)
        except (OSError,NotImplementedError): pass
        self.assertEqual(self.plan()['files'],0)
        with self.assertRaises(ValueError):parse_source(f'research:disk={self.base.anchor}')
    def test_docx_notebook_and_exact_provenance(self):
        doc=self.research/'note.docx'
        with zipfile.ZipFile(doc,'w') as z:z.writestr('word/document.xml','<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Invariant causal</w:t></w:r></w:p></w:body></w:document>')
        nb=self.research/'lab.ipynb'
        nb.write_text(json.dumps({'cells':[{'cell_type':'markdown','source':['Invariant topologique'],'outputs':[{'text':'secret output not indexed'}]}]}))
        self.assertEqual(self.corpus.apply(self.plan())['indexed'],2)
        self.assertTrue(self.corpus.search('invariant causal'))
        self.assertEqual(self.corpus.search('output'),[])
        self.assertTrue(any(x['section']=='cellule 1' for x in self.corpus.search('topologique')))
    def test_bounds_and_dedup(self):
        for i in range(3): (self.research/f'copy{i}.txt').write_text('cohérence expérimentale',encoding='utf-8')
        plan=self.plan(max_files=2)
        self.assertEqual(plan['files'],2);self.assertTrue(plan['sources'][0]['limited'])
        self.corpus.apply(plan)
        self.assertEqual(len(self.corpus.search('cohérence')),1)

if __name__=='__main__':unittest.main()
