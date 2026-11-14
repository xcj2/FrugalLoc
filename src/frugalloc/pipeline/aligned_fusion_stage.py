"""Apply the Python-aligned ranking kernel to this run's fresh Java inputs."""
from pathlib import Path
import argparse,gzip,json,sys

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import aligned_core as core

def rows(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def main():
    p=argparse.ArgumentParser()
    for name in ['input-records','dataset','analysis-root','repo-root','output-dir']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--keep',type=int,default=30);args=p.parse_args()
    inputs=rows(args.input_records);dataset=rows(args.dataset)
    assert len(inputs)==len(dataset)==1 and args.keep==30
    source=inputs[0];row=dataset[0];iid=row['instance_id']
    assert source['instance_id']==iid and not source.get('model_error') and not source.get('file_model_error')
    with gzip.open(args.analysis_root/iid/'graph_bundle.json.gz','rt',encoding='utf-8') as f:bundle=json.load(f)
    order=source.get('file_model_order') or source.get('file_topk')
    result,full=core.align_ranking(bundle,source,row['problem_statement'],order,source['semantic_evidence'],args.repo_root/'_c'/row['base_commit'])
    assert len(result['ranked_candidates'])==30 and len({x['method_index'] for x in result['ranked_candidates']})==30
    result.update({'model':source.get('model'),'gold_methods':source.get('gold_methods',[]),
        'file_model_error':source.get('file_model_error'),'model_error':None})
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'records.jsonl').write_text(json.dumps(result,ensure_ascii=False)+'\n',encoding='utf-8')
    (args.output_dir/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'instance_id':iid,'function_space':len(full),'kept':30}),flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
