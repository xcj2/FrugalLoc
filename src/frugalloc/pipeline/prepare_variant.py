"""Local-only inputs for the repository-wide function-search ablation."""
import argparse,json
from pathlib import Path

def transform(record,mode):
    r=dict(record)
    if mode=='scope':
        r={'instance_id':r['instance_id'],'file_order':[],'file_reranker_called':False,'scope':'whole-repository'}
    else:
        if not r.get('bypass_file_hierarchy') or r.get('fusion_weights',{}).get('file_prior')!=0:
            raise ValueError('Require the original repository-wide, zero-file-prior ranking')
        r['ranked_candidates']=r['ranked_candidates'][:30]
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['scope','keep-ranking'],required=True)
    p.add_argument('--input-records',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    records=[transform(json.loads(l),a.mode) for l in a.input_records.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    (a.output_dir/'records.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
if __name__=='__main__':main()
