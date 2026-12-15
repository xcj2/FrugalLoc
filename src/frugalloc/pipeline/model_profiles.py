"""Wire parameters used by the paper configurations; no retry or prompt changes."""
from copy import deepcopy
from types import SimpleNamespace

MODELS={'qwen':'qwen3.8-flash','gpt-low':'gpt-6.2-sol','deepseek-disabled':'deepseek-flash'}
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

class BufferedCompletion:
    """Expose a finished non-streaming response to the existing chunk readers."""

    def __init__(self, response):
        self.chunk = SimpleNamespace(
            choices=[SimpleNamespace(delta=choice.message, finish_reason=choice.finish_reason)
                     for choice in response.choices],
            usage=response.usage,
            model=response.model,
        )

    def __iter__(self):
        return iter((self.chunk,))

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def wrap_create(create, profile):
    def wrapped(resource, *args, **kwargs):
        parameters = request_parameters(kwargs, profile)
        if profile != 'gpt-low':
            return create(resource, *args, **parameters)

        expects_chunks = parameters.get('stream') is True
        parameters['stream'] = False
        parameters.pop('stream_options', None)
        response = create(resource, *args, **parameters)
        return BufferedCompletion(response) if expects_chunks else response

    return wrapped
