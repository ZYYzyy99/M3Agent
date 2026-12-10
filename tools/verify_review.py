"""Offline verification of selected review files; no model/API/network access."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'rebench/20261206'
def reject(value):raise ValueError('Non-finite JSON value: '+value)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'),parse_constant=reject)
manifest=read(ROOT/'selection/manifest.json')
for row in manifest['files']:
    p=ROOT/row['path']
    assert p.is_file() and p.stat().st_size==row['bytes'],row['path']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],row['path']
json_count=0
for p in ROOT.rglob('*.json'):
    if '.git' not in p.parts:read(p);json_count+=1
reports=[ROOT/'README.md',ROOT/'selection/文件筛选说明.md']+list(RUN.glob('*.md'))+list((RUN/'experiments').glob('*.md'))
bad_links=[]
for p in reports:
    text=p.read_text(encoding='utf-8-sig')
    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text):
        target=target.strip('<>').split('#')[0]
        if not target or re.match(r'^[A-Za-z]+://',target):continue
        if not (p.parent/target).exists():bad_links.append({'report':str(p.relative_to(ROOT)),'target':target})
assert not bad_links,bad_links
totals=read(RUN/'report_totals.json')
assert totals['successful_clips']==totals['planned_clips']==635
assert totals['main_qa_valid']==totals['main_qa_planned']==45
assert totals['main_mcq_correct']==28 and totals['main_mcq_planned']==35
assert totals['no_memory_qa_planned']==10
count=0;clips=0
for video in ('796','830','lvbench','shawshank'):
    folder=RUN/'sources/server_snapshot/output/experiment_results'/('m3-rebench-20261206-'+video)/'run-001'
    summary=read(folder/'summary.json')
    assert summary['status']=='complete' and summary['counts']['conservation_pass']
    clips+=summary['counts']['successful_unique']
    for part in ('qa','qa_nomemory'):
        for p in (folder/part).glob('*.json'):
            if p.name not in ('scores_canonical.json','question_sources.json'):
                q=read(p)
                if 'id' in q and 'answer' in q:count+=1
assert clips==635 and count==55,(clips,count)
secret_patterns=[re.compile(r'\bsk-[A-Za-z0-9_-]{20,}'),re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}'),
                 re.compile(r'\bgithub_pat_[A-Za-z0-9_]{30,}'),re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
                 re.compile(r'\bAKIA[A-Z0-9]{16}\b')]
hits=[]
for row in manifest['files']:
    p=ROOT/row['path']
    if p.suffix.lower() not in ('.py','.json','.md','.yaml','.yml','.txt','.log'):continue
    text=p.read_text(encoding='utf-8-sig')
    for number,line in enumerate(text.splitlines(),1):
        if any(pattern.search(line) for pattern in secret_patterns):hits.append({'path':row['path'],'line':number})
assert not hits,{'possible_credentials':hits}
for row in manifest['files']:
    p=Path(row['path'])
    assert not any('副本' in part or part=='__pycache__' for part in p.parts),row['path']
    assert p.suffix not in ('.pkl','.pickle','.bin','.safetensors','.onnx','.mp4','.wav','.gz','.jsonl'),row['path']
print(json.dumps({'status':'passed','selected_file_hashes':len(manifest['files']),'strict_json_files':json_count,
    'report_links':'passed','formal_clips':clips,'individual_question_files':count,
    'credential_pattern_scan':'no matches in selected files; heuristic, not a proof of absence',
    'media_weights_logs_copies_excluded':True},ensure_ascii=False,indent=2))
