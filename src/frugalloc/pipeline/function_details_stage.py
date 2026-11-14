"""Build the original function cards, keeping fusion Top-10 without a model call."""
from pathlib import Path
import json,sys
import run_function_card_rerank_v1 as stage
from ablation_cards import extract_cards,card_id_for_candidate

class CardsReady(BaseException):pass
def main():
    def argument(flag):return Path(sys.argv[sys.argv.index(flag)+1])
    source=argument('--stage1-records');out=argument('--output-dir')
    records=[json.loads(l) for l in source.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    if len(records)!=1:raise ValueError('This local stage operates on one instance at a time')
    def no_model(*a,**kw):raise CardsReady()
    original=stage.call_model;stage.call_model=no_model
    try:
        try:stage.main()
        except CardsReady:pass
    finally:stage.call_model=original
    r=records[0];iid=r['instance_id'];folder=out/iid
    prompt=folder/'final_prompt.txt'
    card_lines,cards=extract_cards(prompt.read_text(encoding='utf-8'))
    order=[card_id_for_candidate(item,cards) for item in r['ranked_candidates'][:10]]
    if len(order)!=10 or len(set(order))!=10:raise ValueError('Fusion Top-10 mapping is incomplete')
    prompt.write_text('\n'.join(card_lines)+'\n',encoding='utf-8')
    result={'instance_id':iid,'stage1_best_rank':r.get('best_rank'),'gold_methods':r.get('gold_methods') or [],
            'panel_candidate_ids':list(cards),'final_candidate_ids':order,'final_top1_basis':None,
            'final_mode':'fusion-top10-without-function-text-reranking','text_reranker_called':False,
            'input_tokens':0,'output_tokens':0,'total_tokens':0,'card_count':30,'panel_error':None,'final_error':None}
    (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'records.jsonl').write_text(json.dumps(result,ensure_ascii=False)+'\n',encoding='utf-8')
if __name__=='__main__':main()
