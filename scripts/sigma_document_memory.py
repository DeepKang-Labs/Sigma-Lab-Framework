#!/usr/bin/env python3
"""SIGMA Document Memory 0.1: local, reviewed, bounded, read-only-source indexing."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from collections import deque
from itertools import islice
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import unicodedata
import zipfile
import xml.etree.ElementTree as ET

SCHEMA = 1
SCOPES = {'research', 'archive'}
EXTENSIONS = {'.txt','.md','.rst','.tex','.py','.json','.jsonl','.yaml','.yml','.csv','.tsv','.ipynb','.pdf','.docx'}
TEXT_MAX = 2_000_000
BINARY_MAX = 12_000_000
EXTRACT_MAX = 350_000
MAX_FILES = 5000
MAX_BYTES = 500_000_000
SKIP_DIRS = {'.git','.svn','.hg','.venv','venv','node_modules','__pycache__','models','hf-cache','asr-models','sessions','sigma-live','appdata','windows','program files','program files (x86)','programdata','system volume information','$recycle.bin','credentials','secrets','passwords','keyrings','wallets','browser profiles'}
SENSITIVE_NAME = re.compile(r'(^|[_. -])(passwords?|credentials?|secrets?|tokens?|wallets?|mnemonics?|seed[-_ ]?phrase|api[-_ ]?key|private[-_ ]?key|auth[-_ ]?key|cookies?|id_rsa|id_ed25519|access[-_ ]?key)([_. -]|$)', re.I)
SENSITIVE_BODY = re.compile(r'-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|(?:sk-(?:proj-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{25,}|hf_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})|(?:password|passwd|secret|api[_ -]?key|access[_ -]?token)\s*["\']?\s*[:=]\s*["\']?[^\s"\']{8,}|(?:authorization\s*:\s*bearer\s+\S{12,})',re.I)
STOP=set('avec dans pour cela elle elles nous vous leur leurs cette comme plus moins tres sont etre avoir quoi quel quelle quelles quels dont mais donc tout tous toute toutes une des les aux qui que par sur est pas ses ces son mon mes ton tes the and for with from what about how can does why est ce donne moi expliquer explique recherche travaux'.split())

def fold(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',s.casefold()) if not unicodedata.combining(c))

def terms(s):
    return list(dict.fromkeys(t for t in re.findall(r'[^\W_]+',fold(s)) if 3<=len(t)<=45 and t not in STOP))[:16]

def blocked_name(name, directory=False):
    return (name.startswith('.') or name.casefold() in SKIP_DIRS or bool(SENSITIVE_NAME.search(name))
            or name.casefold() in {'local-api-key.txt','supervisor-control.json','stop-request.json'})

def regular_local(p, directory=False):
    """Reject symlinks, Windows junction/reparse points and offline placeholders."""
    st=p.lstat()
    attrs=getattr(st,'st_file_attributes',0)
    # REPARSE_POINT, OFFLINE, RECALL_ON_OPEN, RECALL_ON_DATA_ACCESS.
    if stat.S_ISLNK(st.st_mode) or attrs & (0x400|0x1000|0x40000|0x400000):
        raise ValueError('link/offline')
    if not (stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode)):
        raise ValueError('not regular')
    return st

def root_checked(raw):
    p=Path(raw).absolute()
    if p == p.parent or str(p).startswith(('\\\\','//')):
        raise ValueError('Select a folder, never a disk root or network share.')
    if any(blocked_name(part,True) for part in p.parts[1:]):
        raise ValueError('Protected root name.')
    for parent in reversed([p,*p.parents]):
        regular_local(parent,True)
    return p.resolve(strict=True)

def file_checked(root, rel):
    if not isinstance(rel,str) or not rel or '\\' in rel or ':' in rel:
        raise ValueError('Invalid relative path')
    p=Path(rel)
    if p.is_absolute() or any(x in ('.','..') or blocked_name(x) for x in p.parts):
        raise ValueError('Protected relative path')
    full=root.joinpath(*p.parts)
    for part in [full.parent,*full.parent.parents]:
        if part==root: break
        regular_local(part,True)
    st=regular_local(full)
    if full.resolve(strict=True) != full or not full.is_relative_to(root):
        raise ValueError('Outside allowed root')
    ext=full.suffix.lower()
    if ext not in EXTENSIONS or st.st_size <= 0 or st.st_size > (BINARY_MAX if ext in {'.pdf','.docx'} else TEXT_MAX):
        raise ValueError('Unsupported or too large')
    return full,st

def parse_source(value):
    left,sep,path=value.partition('=')
    scope,colon,label=left.partition(':')
    if not sep or not colon or scope not in SCOPES or not re.fullmatch(r'[A-Za-z0-9_-]{1,48}',label):
        raise ValueError('Use scope:label=folder; scope is research or archive.')
    root=root_checked(path)
    return {'scope':scope,'label':label,'root':str(root)}

def build_plan(sources, max_files=1000, max_bytes=100_000_000):
    if not 1<=max_files<=MAX_FILES or not 1<=max_bytes<=MAX_BYTES:
        raise ValueError('Invalid plan limits.')
    if not sources or len(sources)>12 or len({s['label'] for s in sources})!=len(sources):
        raise ValueError('Use 1–12 distinct source labels.')
    results=[]; total_files=total_bytes=0
    for source in sources:
        root=root_checked(source['root'])
        files=[]; total=0; visited=0; skipped=0; limited=False; stack=deque([root])
        while stack and not limited:
            folder=stack.popleft()
            try:
                regular_local(folder,True)
                with os.scandir(folder) as listing:
                    for entry in sorted(islice(listing,100_001-visited),key=lambda e:(0 if Path(e.name).suffix.lower() in {'.md','.pdf','.docx','.txt','.rst','.tex'} else 1,e.name.casefold())):
                        visited+=1
                        if visited>100_000 or len(files)>=max_files or total_files>=MAX_FILES:
                            limited=True; break
                        p=Path(entry.path)
                        try:
                            if blocked_name(entry.name):
                                skipped+=1; continue
                            if entry.is_dir(follow_symlinks=False):
                                regular_local(p,True); stack.append(p); continue
                            if p.suffix.lower() not in EXTENSIONS:
                                skipped+=1; continue
                            rel=p.relative_to(root).as_posix()
                            _,st=file_checked(root,rel)
                            if total+st.st_size>max_bytes or total_bytes+st.st_size>MAX_BYTES:
                                skipped+=1; limited=True; break
                            files.append({'path':rel,'size':st.st_size,'mtime_ns':st.st_mtime_ns})
                            total+=st.st_size; total_bytes+=st.st_size; total_files+=1
                        except (OSError,ValueError):
                            skipped+=1
            except (OSError,ValueError):
                skipped+=1
        files.sort(key=lambda f:f['path'].casefold())
        results.append({**source,'files':files,'bytes':total,'visited':visited,'skipped':skipped,'limited':limited})
    return {'schema':SCHEMA,'sources':results,'files':total_files,'bytes':total_bytes}

def read_bytes(full,expected):
    st=regular_local(full)
    if st.st_size!=expected['size'] or st.st_mtime_ns!=expected['mtime_ns']:
        raise ValueError('changed since plan')
    flags=os.O_RDONLY|getattr(os,'O_BINARY',0)|getattr(os,'O_NOFOLLOW',0)
    fd=os.open(full,flags)
    with os.fdopen(fd,'rb') as f:
        opened=os.fstat(f.fileno())
        if (opened.st_size,opened.st_mtime_ns)!=(st.st_size,st.st_mtime_ns):
            raise ValueError('changed while opening')
        raw=f.read(st.st_size+1)
        after=os.fstat(f.fileno())
        if len(raw)!=st.st_size or (after.st_mtime_ns,after.st_size)!=(st.st_mtime_ns,st.st_size):
            raise ValueError('changed while reading')
    return raw

def decode(raw):
    if raw.startswith((b'\xff\xfe',b'\xfe\xff')): return raw.decode('utf-16')
    try: return raw.decode('utf-8-sig')
    except UnicodeError: return raw.decode('cp1252')  # Windows text; control bytes rejected below.

def extract(raw,ext):
    if ext=='.pdf':
        try: from pypdf import PdfReader
        except ImportError as exc: raise ValueError('PDF requires pypdf') from exc
        reader=PdfReader(io.BytesIO(raw))
        if reader.is_encrypted or len(reader.pages)>200: raise ValueError('encrypted or too many pages')
        sections=[]; total=0
        for num,page in enumerate(reader.pages,1):
            t=page.extract_text() or ''
            total+=len(t)
            if total>EXTRACT_MAX: raise ValueError('extracted text too large')
            if t.strip(): sections.append((f'page {num}',t))
    elif ext=='.docx':
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            info=z.getinfo('word/document.xml')
            if info.file_size>3_000_000: raise ValueError('DOCX XML too large')
            xml=z.read(info)
        if b'<!DOCTYPE' in xml.upper() or b'<!ENTITY' in xml.upper(): raise ValueError('XML entities not allowed')
        tree=ET.fromstring(xml)
        ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        text='\n'.join(''.join(n.text or '' for n in p.findall('.//w:t',ns)) for p in tree.findall('.//w:p',ns))
        sections=[('document',text)]
    elif ext=='.ipynb':
        obj=json.loads(decode(raw)); sections=[]
        for i,cell in enumerate(obj.get('cells',[]),1):
            if cell.get('cell_type') not in ('markdown','code','raw'): continue
            t=cell.get('source','')
            if isinstance(t,list): t=''.join(t)
            if isinstance(t,str): sections.append((f'cellule {i}',t))
    else:
        text=decode(raw)
        sections=[('texte',text)]
    if not sections or sum(len(s) for _,s in sections)>EXTRACT_MAX:
        raise ValueError('empty or extracted text too large')
    for _,text in sections:
        if '\x00' in text or SENSITIVE_BODY.search(text):
            raise ValueError('possible secret or binary')
    sections=[(n,t) for n,t in sections if t.strip()]
    if not sections: raise ValueError('empty extraction')
    return sections

def make_chunks(sections):
    for section,text in sections:
        for pos in range(0,len(text),500):
            body=text[pos:pos+680]
            if body.strip(): yield section,pos,body

class Corpus:
    """One local SQLite FTS5 index, shared read-only at query time."""
    def __init__(self, path): self.path=Path(path)
    @contextmanager
    def connect(self, write=False):
        if not write and not self.path.is_file():
            yield None; return
        if write: self.path.parent.mkdir(parents=True,exist_ok=True)
        c=sqlite3.connect(str(self.path),timeout=10)
        try:
            c.execute('PRAGMA foreign_keys=ON')
            c.execute('PRAGMA busy_timeout=10000')
            if write:
                c.execute('PRAGMA secure_delete=ON')
                c.executescript("""
                CREATE TABLE IF NOT EXISTS corpus_files (
                    id INTEGER PRIMARY KEY, label TEXT NOT NULL, scope TEXT NOT NULL,
                    root TEXT NOT NULL, rel TEXT NOT NULL, size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL, sha TEXT NOT NULL,
                    UNIQUE(label,root,rel));
                CREATE INDEX IF NOT EXISTS corpus_scope ON corpus_files(scope,label);
                CREATE TABLE IF NOT EXISTS corpus_parts (
                    id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL REFERENCES corpus_files(id) ON DELETE CASCADE,
                    section TEXT NOT NULL, offset INTEGER NOT NULL, body TEXT NOT NULL, title TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS corpus_part_file ON corpus_parts(file_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS corpus_fts USING fts5(body,title,content='corpus_parts',content_rowid='id', tokenize='unicode61 remove_diacritics 2');
                CREATE TRIGGER IF NOT EXISTS corpus_insert AFTER INSERT ON corpus_parts BEGIN
                  INSERT INTO corpus_fts(rowid,body,title) VALUES (new.id,new.body,new.title);
                END;
                CREATE TRIGGER IF NOT EXISTS corpus_delete AFTER DELETE ON corpus_parts BEGIN
                  INSERT INTO corpus_fts(corpus_fts,rowid,body,title) VALUES ('delete',old.id,old.body,old.title);
                END;
                """)
            else: c.execute('PRAGMA query_only=ON')
            yield c
            if write: c.commit()
        except BaseException:
            c.rollback(); raise
        finally: c.close()
    def apply(self,plan):
        if plan.get('schema')!=SCHEMA or not isinstance(plan.get('sources'),list) or not 1<=len(plan['sources'])<=12:
            raise ValueError('Invalid plan schema')
        seen=set(); count=0; budget=0; result={'indexed':0,'unchanged':0,'skipped':0,'reasons':{},'sources':{}}
        for source in plan['sources']:
            # Revalidate the manifest and all paths; no ad-hoc model-supplied path.
            if source['label'] in seen or source['scope'] not in SCOPES or not re.fullmatch(r'[A-Za-z0-9_-]{1,48}',source['label']):
                raise ValueError('Invalid source')
            seen.add(source['label'])
            for item in source['files']:
                size=item['size']
                if type(size) is not int or not 0<size<=BINARY_MAX: raise ValueError('Invalid planned size')
                count+=1;budget+=size
                if count>MAX_FILES or budget>MAX_BYTES: raise ValueError('Plan budget exceeded')
        with self.connect(True) as c:
            for source in plan['sources']:
                root=root_checked(source['root']); label=source['label'];scope=source['scope']
                old=c.execute('SELECT DISTINCT root,scope FROM corpus_files WHERE label=?',(label,)).fetchall()
                if any(r!=str(root) or s!=scope for r,s in old):
                    raise ValueError('Source label already bound to another folder or scope. Forget explicitly first.')
                report={'indexed':0,'unchanged':0,'skipped':0}; result['sources'][label]=report
                for item in source['files']:
                    try:
                        full,st=file_checked(root,item['path'])
                        raw=read_bytes(full,item)
                        sha=hashlib.sha256(raw).hexdigest()
                        previous=c.execute('SELECT id,sha FROM corpus_files WHERE label=? AND root=? AND rel=?',(label,str(root),item['path'])).fetchone()
                        if not previous:
                            n, used = c.execute('SELECT COUNT(*),COALESCE(SUM(size),0) FROM corpus_files').fetchone()
                            if n >= MAX_FILES or used + st.st_size > MAX_BYTES:
                                raise ValueError('index budget exceeded')
                        if previous and previous[1]==sha:
                            c.execute('UPDATE corpus_files SET size=?,mtime_ns=? WHERE id=?',(st.st_size,st.st_mtime_ns,previous[0]))
                            key='unchanged'
                        else:
                            try:
                                sections=extract(raw,full.suffix.lower())
                            except ValueError:
                                raise
                            except Exception as exc:
                                raise ValueError("unreadable document") from exc
                            if previous: c.execute('DELETE FROM corpus_files WHERE id=?',(previous[0],))
                            cur=c.execute('INSERT INTO corpus_files(label,scope,root,rel,size,mtime_ns,sha) VALUES(?,?,?,?,?,?,?)',(label,scope,str(root),item['path'],st.st_size,st.st_mtime_ns,sha))
                            # Title is the filename, never an absolute private path.
                            c.executemany('INSERT INTO corpus_parts(file_id,section,offset,body,title) VALUES(?,?,?,?,?)',((cur.lastrowid,section,pos,body,full.name) for section,pos,body in make_chunks(sections)))
                            key='indexed'
                    except (OSError,ValueError,UnicodeError,zipfile.BadZipFile,KeyError,ET.ParseError,TypeError) as exc:
                        # Do not put actual source content, paths or secret values in summary.
                        key='skipped'; reason=str(exc) if isinstance(exc,ValueError) and str(exc) in {'possible secret or binary','changed since plan','PDF requires pypdf','empty or extracted text too large','encrypted or too many pages','extracted text too large','Unsupported or too large','unreadable document','index budget exceeded'} else type(exc).__name__
                        result['reasons'][reason]=result['reasons'].get(reason,0)+1
                        # A reviewed manifest entry which can no longer be read must not leave a stale active excerpt.
                        c.execute('DELETE FROM corpus_files WHERE label=? AND root=? AND rel=?',(label,str(root),item['path']))
                    report[key]+=1;result[key]+=1
                c.commit()  # bounded batches at source boundary
        return result
    def status(self):
        with self.connect() as c:
            if c is None: return {'files':0,'parts':0,'sources':[]}
            rows=c.execute('SELECT label,scope,COUNT(*) FROM corpus_files GROUP BY label,scope ORDER BY label').fetchall()
            return {'files':sum(r[2] for r in rows),'parts':c.execute('SELECT COUNT(*) FROM corpus_parts').fetchone()[0],
                    'sources':[{'label':a,'scope':b,'files':n} for a,b,n in rows]}
    def forget(self,label):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,48}',label): raise ValueError('Invalid label')
        with self.connect(True) as c:
            n=c.execute('DELETE FROM corpus_files WHERE label=?',(label,)).rowcount
        return {'removed':n,'label':label}
    def search(self,question,include_archive=False,limit=2,excerpt=210):
        if not isinstance(question,str) or not 1<=len(question)<=4000: return []
        query=terms(question)
        if not query:return []
        expr=' OR '.join('"'+t+'"' for t in query)
        limit=max(1,min(4,int(limit))); excerpt=max(80,min(500,int(excerpt)))
        with self.connect() as c:
            if c is None:return []
            rows=c.execute("""SELECT f.label,f.scope,f.rel,f.sha,p.section,p.offset,p.body,
                      bm25(corpus_fts,1.0,0.5) AS score
                FROM corpus_fts JOIN corpus_parts p ON p.id=corpus_fts.rowid
                JOIN corpus_files f ON f.id=p.file_id
                WHERE corpus_fts MATCH ? AND (f.scope='research' OR (?=1 AND f.scope='archive'))
                ORDER BY score, f.label, f.rel, p.offset LIMIT 64""",(expr,int(include_archive is True))).fetchall()
        found=[]; used=set()
        for label,scope,rel,sha,section,offset,body,score in rows:
            if sha in used:continue
            used.add(sha)
            start=0
            for m in re.finditer(r'[^\W_]+',body):
                if fold(m.group()) in query:
                    start=max(0,min(m.start()-70,len(body)-excerpt));break
            found.append({'name':f'{label}/{rel}'[:180],'source':label,'scope':scope,'path':rel,'sha256':sha,'section':section,'offset':offset+start,'chunk':offset//500,'text':body[start:start+excerpt]})
            if len(found)>=limit:break
        return found

def summary(plan):
    return {'files':plan['files'],'bytes':plan['bytes'],'sources':[{k:v for k,v in x.items() if k not in ('files','root')}|{'files':len(x['files'])} for x in plan['sources']]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,help='SIGMA-Live runtime root, not a document source')
    sp=p.add_subparsers(dest='command',required=True)
    plan=sp.add_parser('plan',help='List metadata only. Review the JSON before apply.')
    plan.add_argument('--source',action='append',required=True)
    plan.add_argument('--out',required=True)
    plan.add_argument('--max-files',type=int,default=1000)
    plan.add_argument('--max-bytes',type=int,default=100_000_000)
    apply=sp.add_parser('apply',help='Index approved manifest into local FTS5.')
    apply.add_argument('--plan',required=True)
    sp.add_parser('status')
    q=sp.add_parser('search');q.add_argument('question');q.add_argument('--archive',action='store_true')
    forget=sp.add_parser('forget');forget.add_argument('--label',required=True)
    args=p.parse_args()
    corpus=Corpus(Path(args.root)/'memory'/'sigma_corpus.sqlite3')
    try:
        if args.command=='plan':
            data=build_plan([parse_source(s) for s in args.source],args.max_files,args.max_bytes)
            dest=Path(args.out)
            with dest.open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
            result=summary(data)
        elif args.command=='apply':
            path=Path(args.plan)
            if path.stat().st_size>8_000_000:raise ValueError('Manifest too large')
            result=corpus.apply(json.loads(path.read_text(encoding='utf-8-sig')))
        elif args.command=='status':result=corpus.status()
        elif args.command=='search':result=corpus.search(args.question,include_archive=args.archive)
        else:result=corpus.forget(args.label)
        print(json.dumps(result,ensure_ascii=True,indent=2))
    except (OSError,ValueError,sqlite3.Error,KeyError,TypeError) as exc:
        p.exit(1,'Corpus operation stopped: '+str(exc)+'\n')

if __name__=='__main__':main()
