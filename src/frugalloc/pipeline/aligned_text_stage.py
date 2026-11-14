"""Use the existing text-rerank prompt with the aligned full-ranking contract."""
from pathlib import Path
import json,os,sys
import java_function_model_rerank as stage

original_call=stage.call_model
def strict_call(client,model,prompt,valid):
    ids,usage,raw=original_call(client,model,prompt,valid)
    # Preserve the model's response and usage before enforcing the same
    # complete-Top-10 contract. The original stage's exception path otherwise
    # writes an empty response, losing diagnostic evidence.
    context=json.loads(os.environ['COST_CONTEXT']);iid=context['instance_id']
    destination=Path(sys.argv[sys.argv.index('--output-dir')+1])/iid
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'strict_rerank_raw_response.txt').write_text(raw,encoding='utf-8')
    (destination/'strict_rerank_usage.json').write_text(json.dumps(usage,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if len(ids)!=min(10,len(valid)):raise ValueError('Function reranking returned an incomplete Top-10')
    if not all(isinstance(usage.get(k),int) for k in ['prompt_tokens','completion_tokens','total_tokens']):
        raise ValueError('Function reranking usage is incomplete')
    return ids,usage,raw

stage.call_model=strict_call
if __name__=='__main__':raise SystemExit(stage.main())
