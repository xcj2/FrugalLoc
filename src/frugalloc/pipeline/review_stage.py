"""Current compressed/ranking-only review, inside the full cost timing boundary."""
from pathlib import Path
import base64,hashlib,importlib,inspect,io,json,os,re,sys
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ADAPTER=HERE.parent/'engines'/'python'
sys.path.insert(0,str(ADAPTER))
sys.path.insert(0,str(HERE))
from ranking_only_review_contract import SYSTEM_PROMPT,build_ranking_only_prompt,validate_response
from stable_review_contract import build_stable_prompt
from ranking_compat import complete_ranking_prediction
SCALE=0.7076086956521721

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def compress_sources(images):
    graph=[];sources=[];audit=[]
    for raw in images:
        path=Path(raw)
        if path.name in ['candidate_relation_topology.png','candidate_relations.png']:
            graph.append(path);continue
        dest=path.parent/'compressed_review'/path.name;dest.parent.mkdir(exist_ok=True)
        with Image.open(path) as im:
            im=im.convert('RGB');ys,xs=np.nonzero(np.asarray(im).min(axis=2)<160)
            assert len(xs),'No source ink'
            right=min(im.width,int(xs.max())+17);bottom=min(im.height,int(ys.max())+17)
            crop=im.crop((0,0,right,bottom));size=(max(32,round(right*SCALE)),max(32,round(bottom*SCALE)))
            crop.resize(size,Image.Resampling.BILINEAR).save(dest,format='PNG',optimize=True)
        sources.append(dest);audit.append({'original':str(path),'original_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'compressed':str(dest),'compressed_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'size':size,'scale':SCALE})
    return graph+sources,audit

def rank_once(client,model,prompt,images,allowed,output_dir,limit):
    assert len(allowed)==10
    compressed,audit=compress_sources(images)
    content=[{'type':'text','text':prompt}]+[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode('ascii'),'detail':'high'}} for p in compressed]
    save(output_dir/'compressed_input_audit.json',{'sources':audit,'relation_images_unchanged':[str(p) for p in compressed if p.name in ['candidate_relation_topology.png','candidate_relations.png']],
        'output_contract':'ranking-only-json-object','max_completion_tokens':limit,'upstream_reused':False})
    (output_dir/'ranking_only_prompt.txt').write_text(prompt,encoding='utf-8')
    parts=[];usage={}
    stream=client.chat.completions.create(model=model,messages=[{'role':'system','content':SYSTEM_PROMPT},{'role':'user','content':content}],
        temperature=0,max_completion_tokens=limit,extra_body={'enable_thinking':False},response_format={'type':'json_object'},
        stream=True,stream_options={'include_usage':True})
    for chunk in stream:
        if chunk.choices and isinstance(chunk.choices[0].delta.content,str):parts.append(chunk.choices[0].delta.content)
        if chunk.usage:usage=chunk.usage.model_dump(exclude_none=True)
    raw=''.join(parts).strip();(output_dir/'ranking_only_raw_response.txt').write_text(raw,encoding='utf-8');save(output_dir/'ranking_only_usage.json',usage)
    try:order=validate_response(raw,allowed)
    except (ValueError,TypeError,AttributeError):order=complete_ranking_prediction(raw,{f:f for f in allowed})
    if not usage:raise RuntimeError('Final review usage missing; do not treat as zero')
    return order,{},raw,usage

def argument(flag):return sys.argv[sys.argv.index(flag)+1]

def python_main():
    global SYSTEM_PROMPT
    without_text='--without-function-text-reranking' in sys.argv
    if without_text:
        SYSTEM_PROMPT=SYSTEM_PROMPT.replace('PRELIMINARY TEXT ORDER','PRELIMINARY FUSION ORDER').replace('The previous rationale is an\nunverified hypothesis. ', '')
    from fusion_review_contract import build_fusion_prompt
    prompt_builder=build_fusion_prompt if without_text else build_stable_prompt
    import run_function_statement_visual_rerank_v1 as review
    import run_statement_two_stage_v1 as statement
    from source_visibility import complete_panels
    from common_prompt_adapter import common_prompt
    holder={};anon=review.anonymize_functions_for_blind_visual;relations=review.candidate_dependency_relations
    def anonymous(*a,**kw):
        value=anon(*a,**kw);holder['mapping']=value[1];return value
    def dependency(*a,**kw):
        value=relations(*a,**kw);holder['relations']=value;return value
    renderer=statement.render_source_context_function_panels
    def render(*a,**kw):
        blocks=[]
        def profile(frame,event,value):
            if event=='return' and frame.f_code.co_name=='render_source_context_function_panels':
                blocks.extend(frame.f_locals['blocks'][key] for key in frame.f_locals['order'])
        sys.setprofile(profile)
        try:paths=renderer(*a,**kw)
        finally:sys.setprofile(None)
        out=Path(inspect.signature(renderer).bind(*a,**kw).arguments['output'])
        assert paths and blocks
        complete,repairs=complete_panels(blocks,out.parent,statement)
        save(out.parent/'source_visibility_audit.json',{'extensions':repairs,'source_blocks':len(blocks),'selected_rows_unchanged':True})
        return [Path(p['path']) for p in complete]
    def rank(client,model,prompt,images,expected,allowed):
        iid=json.loads(os.environ['COST_CONTEXT'])['instance_id'];cards=Path(argument('--base-prompt-dir'))/iid/'final_prompt.txt'
        rels=[r['relation_id'] for r in holder.get('relations',[]) if r.get('relation_id')]
        full,_=prompt_builder(common_prompt(prompt),holder['mapping'],cards.read_text(encoding='utf-8'),rels)
        if not any(Path(p).name=='candidate_relation_topology.png' for p in images):
            full=full.replace('using the attached source panels and relation graph.','using the attached source panels. No relation graph is available for this shortlist.')
            full=full.replace('All F IDs are aligned across the source panels, graph, and candidate cards.','All F IDs are aligned across the source panels and candidate cards.')
            full=full.replace('The supplied graph covers the F shortlist only.','There are no supplied relation IDs.')
        dest=Path(argument('--output-dir'))/iid
        return rank_once(client,model,build_ranking_only_prompt(full),images,allowed,dest,1280)
    review.anonymize_functions_for_blind_visual=anonymous;review.candidate_dependency_relations=dependency
    statement.render_source_context_function_panels=render;review.rank_functions=rank
    return review.main()

def java_main():
    import java_codegraph_model_rerank as review
    def call(client,model,prompt,images,valid):
        begin=prompt.index('Return ONLY JSON');end=prompt.index('FUNCTION CARDS:',begin)
        prompt=prompt[:begin]+('Return ONLY one JSON object with the sole key ranked_candidate_ids. Its value must contain all ten actual F identifiers exactly once, ordered by localization likelihood. Output no explanations or other fields.\n\n')+prompt[end:]
        iid=json.loads(os.environ['COST_CONTEXT'])['instance_id'];dest=Path(argument('--output-dir'))/iid
        return rank_once(client,model,prompt,images,valid,dest,1024)
    review.call_model=call
    return review.main()

if __name__=='__main__':
    java_main() if os.environ.get('COST_LANGUAGE')=='java' else python_main()
