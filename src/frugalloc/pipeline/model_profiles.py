"""Wire parameters used by the paper configurations; no retry or prompt changes."""
from copy import deepcopy

MODELS={'qwen':'qwen3.8-flash','gpt-low':'gpt-6.1-sol','deepseek-disabled':'deepseek-flash'}
def resolve_profile(model,profile=None):
    if profile is None:
        profile=next((k for k,v in MODELS.items() if v==model),None)
    if profile not in MODELS or MODELS[profile]!=model:
        raise ValueError('Choose the matching paper model/profile: '+', '.join(MODELS))
    return profile

def request_parameters(kwargs,profile):
    result=deepcopy(kwargs)
    resolve_profile(result.get('model'),profile)
    if profile=='qwen':return result
    body=dict(result.get('extra_body') or {})
    for k in ['enable_thinking','thinking_budget','thinking']:body.pop(k,None)
    if profile=='gpt-low':
        for k in ['temperature','top_p','top_logprobs','logprobs']:result.pop(k,None)
        if body:result['extra_body']=body
        else:result.pop('extra_body',None)
        result['reasoning_effort']='low'
        budget=result.pop('max_tokens',None)
        result['max_completion_tokens']=max(4096,int(result.get('max_completion_tokens') or budget or 0))
    else:
        budget=result.pop('max_completion_tokens',None)
        if budget is not None:result['max_tokens']=budget
        body['thinking']={'type':'disabled'};result['extra_body']=body
        result.pop('reasoning_effort',None)
    return result

def wrap_create(create,profile):
    def wrapped(resource,*args,**kwargs):
        return create(resource,*args,**request_parameters(kwargs,profile))
    return wrapped
