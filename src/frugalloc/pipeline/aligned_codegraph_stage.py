"""Use the aligned Java source selector and the frozen rank-only review."""
from pathlib import Path
import base64,gzip,json,sys

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import aligned_core as core
import java_codegraph_model_rerank as review
from review_stage import compress_sources
from ranking_only_review_contract import SYSTEM_PROMPT,validate_response

def argument(flag):return Path(sys.argv[sys.argv.index(flag)+1])
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

dataset=[json.loads(x) for x in argument('--dataset').read_text(encoding='utf-8-sig').splitlines() if x.strip()]
assert len(dataset)==1
row=dataset[0];iid=row['instance_id'];repo=argument('--repo-root')/'_c'/row['base_commit']
with gzip.open(argument('--analysis-root')/iid/'graph_bundle.json.gz','rt',encoding='utf-8') as f:bundle=json.load(f)
destination=argument('--output-dir')/iid

def render(methods,items,image_dir):
    paths,detail=core.prepare_source_images(bundle,repo,items,row['problem_statement'],image_dir)
    save(destination/'source_selection.json',detail)
    return [str(path) for path in paths]

def call(client,model,prompt,images,valid):
    begin=prompt.index('Return ONLY JSON');end=prompt.index('FUNCTION CARDS:',begin)
    prompt=prompt[:begin]+('Return ONLY one JSON object with the sole key ranked_candidate_ids. Its value must contain all ten actual F identifiers exactly once, ordered by localization likelihood. Output no explanations or other fields.\n\n')+prompt[end:]
    compressed,audit=compress_sources(images)
    save(destination/'compressed_input_audit.json',{'sources':audit,'image_order':[str(p) for p in compressed],
        'output_contract':'ranking-only-json-object','max_completion_tokens':1024})
    (destination/'ranking_only_prompt.txt').write_text(prompt,encoding='utf-8')
    content=[{'type':'text','text':prompt}]+[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(Path(p).read_bytes()).decode('ascii'),'detail':'high'}} for p in compressed]
    parts=[];usage=None;finish=None
    stream=client.chat.completions.create(model=model,messages=[{'role':'system','content':SYSTEM_PROMPT},
        {'role':'user','content':content}],temperature=0,max_completion_tokens=1024,
        response_format={'type':'json_object'},extra_body={'enable_thinking':False,'thinking_budget':0},
        stream=True,stream_options={'include_usage':True})
    try:
        for chunk in stream:
            if chunk.choices:
                part=chunk.choices[0].delta.content
                if isinstance(part,str):parts.append(part)
                if chunk.choices[0].finish_reason:finish=chunk.choices[0].finish_reason
            if getattr(chunk,'usage',None):usage=chunk.usage.model_dump(exclude_none=True)
    finally:stream.close()
    raw=''.join(parts).strip();(destination/'ranking_only_raw_response.txt').write_text(raw,encoding='utf-8')
    save(destination/'ranking_only_usage.json',{'usage':usage,'finish_reason':finish})
    if usage is None or not all(isinstance(usage.get(k),int) for k in ['prompt_tokens','completion_tokens','total_tokens']):
        raise ValueError('Code-graph review usage is incomplete')
    order=validate_response(raw,valid)
    return order,{},raw,usage

review.render_code_images=render
review.call_model=call
if __name__=='__main__':raise SystemExit(review.main())
