"""Java front end using the Python ranking and source-selection kernels.

No model calls and no benchmark targets are used by this module.
"""
from __future__ import annotations
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import json, re, sys

HERE=Path(__file__).resolve().parent
VENDOR=HERE.parent
for directory in [VENDOR/'engines'/'java',VENDOR/'engines'/'python',VENDOR/'engines'/'fusion',VENDOR/'pipeline']:
    sys.path.insert(0,str(directory))
import java_current_static as java
import run_function_fullrank_v1 as ranker
import run_statement_two_stage_v1 as statement
from probe_llm_behavior_seeds_v1 import identifier_terms
from swebench_function_behavior_v2 import BehaviorProfile, CALL_TAGS, behavior_direct_anchors
from swebench_stage1_integrated_llm_v20 import evidence_token_sets
from swebench_multilevel_retrieval_v25 import _bm25
from swebench_program_graph_v11 import MethodRecord,GraphBundle,LocalProgramGraph,TypedGraph
from run_function_rrf_v6 import rare_symbol_matches

KIND_MAP={
    'if_statement':'If','while_statement':'While','for_statement':'For','enhanced_for_statement':'For',
    'do_statement':'While','try_statement':'Try','catch_clause':'ExceptHandler',
    'synchronized_statement':'With','switch_statement':'If','switch_expression':'If',
    'throw_statement':'Raise','return_statement':'Return','assert_statement':'Assert',
    'break_statement':'Break','continue_statement':'Continue','yield_statement':'Yield',
    'local_variable_declaration':'Assign','assignment_expression':'Assign',
    'expression_statement':'Expr','update_expression':'AugAssign',
}
COMPOUNDS={'If','While','For','Try','ExceptHandler','With','Match'}

def walk(node):
    yield node
    for child in node.named_children:yield from walk(child)

def text(node,source):return source[node.start_byte:node.end_byte].decode('utf-8',errors='replace')

@lru_cache(maxsize=16)
def parsed_file(repository:str,name:str):
    source=(Path(repository)/name).read_bytes()
    tree=java.JAVA_PARSER.parse(source)
    nodes=list(walk(tree.root_node))
    callables=[n for n in nodes if n.type in java.CALLABLE_NODES or n.type in {'static_initializer','block'}]
    return source,tree,callables

def method_node(repository,record):
    source,tree,nodes=parsed_file(str(repository),record.file)
    initializer='<' in record.qualname.rsplit('.',1)[-1]
    choices=[n for n in nodes if n.start_point.row+1==record.start and n.end_point.row+1==record.end
             and (n.type not in {'block','static_initializer'} or initializer)]
    if initializer and any(n.type=='static_initializer' for n in choices):choices=[n for n in choices if n.type=='static_initializer']
    if len(choices)>1:
        leaf=record.qualname.rsplit('.',1)[-1]
        named=[n for n in choices if n.child_by_field_name('name') is not None and text(n.child_by_field_name('name'),source)==leaf]
        if named:choices=named
    if len(choices)>1:
        typed=[n for n in choices if record.label.endswith('('+','.join(java._parameter_types(n,source))+')')]
        if typed:choices=typed
    if len(choices)!=1:raise ValueError('Cannot uniquely resolve Java declaration: '+record.label)
    node=choices[0]
    return source,node

def method_document_and_profile(repository,record,index):
    source,node=method_node(repository,record)
    tokens=Counter(identifier_terms(record.qualname)+identifier_terms(record.signature)+identifier_terms(record.file))
    profile=BehaviorProfile(index=index,method_name=record.qualname.rsplit('.',1)[-1],class_name=record.qualname.rpartition('.')[0])
    profile.names.update(identifier_terms(record.qualname))
    body=node.child_by_field_name('body')
    top_statements=list(body.named_children) if body is not None else []
    top_statements=[n for n in top_statements if n.type not in {'line_comment','block_comment'}]
    if len(top_statements)==1:
        item=top_statements[0]
        descendants=list(walk(item))
        profile.wrapper_only=(item.type in {'return_statement','expression_statement'} and
            any(n.type=='method_invocation' for n in descendants) and
            not any(n.type in {'assignment_expression','update_expression','object_creation_expression','binary_expression','ternary_expression'} for n in descendants))
    for item in walk(node):
        kind=item.type
        if kind=='identifier':
            parent=item.parent
            # Declaration names and formal arguments already occur in the signature.
            if parent is not None and parent.type in java.CALLABLE_NODES and parent.child_by_field_name('name')==item:continue
            if parent is not None and parent.type in {'formal_parameter','spread_parameter'} and parent.child_by_field_name('name')==item:continue
            value=text(item,source);tokens.update(identifier_terms(value));profile.names.update(identifier_terms(value))
        elif kind=='string_literal':
            value=text(item,source)[1:-1]
            if len(value)<=100:tokens.update(identifier_terms(value));profile.names.update(identifier_terms(value))
        if kind=='return_statement':
            tokens['return']+=1;profile.tags.update(['return','return_value'])
            if any(n.type=='method_invocation' for n in item.named_children):profile.tags['return_call']+=1
        elif kind=='throw_statement':tokens['raise']+=1;profile.tags.update(['raise','exception'])
        elif kind in {'try_statement','catch_clause'}:tokens['handle']+=1;profile.tags.update(['try','error_handler'])
        elif kind in {'if_statement','ternary_expression','switch_expression','switch_statement','assert_statement'}:profile.tags.update(['branch','condition','guard'])
        elif kind=='binary_expression':
            operator=item.child_by_field_name('operator')
            if operator is not None and text(operator,source) in {'==','!=','<','>','<=','>='}:profile.tags.update(['compare','predicate'])
        elif kind in {'instanceof_expression','cast_expression'}:profile.tags['type_check' if kind=='instanceof_expression' else 'convert']+=1
        elif kind in {'local_variable_declaration','assignment_expression','update_expression'}:
            profile.tags.update(['assign','write'])
            if kind=='update_expression' or (kind=='assignment_expression' and any(c.type in {'+=','-=','*=','/=','%='} for c in item.children)):profile.tags['mutate']+=1
            left=item.child_by_field_name('left')
            if left is not None and left.type in {'field_access','array_access'}:profile.tags['state_write']+=1
        elif kind=='method_invocation':
            profile.tags['call']+=1
            name=item.child_by_field_name('name');leaf=text(name,source).lower() if name is not None else ''
            tag=CALL_TAGS.get(leaf)
            if tag:profile.tags[tag]+=1
            # Java collection operations express the same mutation concept.
            if leaf in {'add','addall','remove','removeall','clear','put','putall','set'}:profile.tags['mutate']+=1
        elif kind=='object_creation_expression':profile.tags['constructor']+=1
        elif kind=='array_access':profile.tags['subscript']+=1
        elif kind in {'for_statement','enhanced_for_statement','while_statement','do_statement'}:profile.tags['loop']+=1
    profile.root_score=sum(profile.tags[t] for t in ['return_value','raise','state_write','write','branch','condition','type_check','format_output','mutate','dispatch'])
    return tokens,profile

def shared_bundle(raw,selected=None):
    methods=[MethodRecord(label=str(m['label']),file=str(m['file']),qualname=str(m.get('qualname') or m['label'].split('::',1)[1].split('(',1)[0]),
        signature=str(m.get('signature') or m['label'].split('::',1)[1]),start=int(m['start']),end=int(m['end']),lines=int(m.get('lines') or m['end']-m['start']+1)) for m in raw['methods']]
    graph=raw['repository_graph']
    # Java bundles also store descriptive traversal metadata under edges;
    # the shared graph accepts only actual method-to-method relations.
    edges={k:[tuple(map(int,p)) for p in graph.get('edges',{}).get(k,[])]
           for k in ['calls','overrides','field_producers','reads_field','writes_field']}
    repository=TypedGraph(node_types=list(graph.get('node_types') or ['function']*len(methods)),node_labels=list(graph.get('node_labels') or [m.label for m in methods]),edges=edges)
    local=[]
    for i in selected or []:
        original=raw['local_graphs'][i]
        local.append(LocalProgramGraph(method_index=i,
            nodes=[(KIND_MAP.get(str(n[0]),'Expr'),int(n[1]),int(n[2]),0) for n in original['nodes']],
            ast_edges=[tuple(e) for e in original['ast_edges']],cfg_edges=[tuple(e) for e in original['cfg_edges']],
            cdg_edges=[tuple(e) for e in original['cdg_edges']],ddg_edges=[tuple(e) for e in original['ddg_edges']],
            statement_text={int(k):v for k,v in original['statement_text'].items()},
            definitions={int(k):tuple(v) for k,v in original['definitions'].items()},uses={int(k):tuple(v) for k,v in original['uses'].items()},score=0,direct_score=0))
    return GraphBundle(version='java-shared-kernel',instance_id=raw['instance_id'],methods=methods,channels={},repository_graph=repository,local_graphs=local,statistics=raw.get('statistics',{}))

def align_ranking(raw,old,issue,file_order,evidence,repository):
    bundle=shared_bundle(raw)
    features={int(x['method_index']):x for x in old['ranked_candidates']}
    allowed=set(features)
    ev=SimpleNamespace(mode=evidence['mode'],symbols=tuple(evidence['symbols']),concepts=tuple(evidence['concepts']),roles=tuple(evidence['roles']))
    docs={};profiles={}
    for i in allowed:docs[i],profiles[i]=method_document_and_profile(repository,bundle.methods[i],i)
    query=set().union(*evidence_token_sets(ev))
    scores,_=_bm25(docs,sorted(query)) if query else ({},{})
    _,symbols,identity=rare_symbol_matches(ev,docs,bundle)
    reasons=behavior_direct_anchors(profiles,ev,issue)
    behavior={i:ranker._behavior_compatibility(profiles[i],ev,reasons.get(i)) for i in allowed}
    file_rank={name:r for r,name in enumerate(file_order,1)}
    priors={i:1/max(1,file_rank[bundle.methods[i].file]) for i in allowed}
    structural=sorted(allowed,key=lambda i:features[i]['v5_rank'])
    semantic=ranker._semantic_order(bundle,allowed,scores,symbols,identity)
    ordered=ranker._rank_all(bundle,allowed,structural,semantic,scores,symbols,identity,25,
        fusion_mode='score-anchor-behavior',exact_symbol_weight=.014,behavior_weight=.024,file_prior_weight=.044,
        behavior_scores=behavior,file_prior_scores=priors,file_local_rrf=True,file_local_rrf_offset=5)
    ordered=ranker._balanced_hierarchical_ranking(ordered)
    return {'instance_id':raw['instance_id'],'ranking_architecture':'python-shared-kernel-java-front-end',
        'function_space_size':len(allowed),'ranked_candidates':ordered[:30],
        'semantic_query_size':len(query),'file_topk':file_order[:10],
        'semantic_evidence':evidence,'alignment':{'global_offset':25,'local_offset':5,'coefficients':[.014,.024,.044],
        'behavior_normalization':'positive maximum','file_prior':'raw reciprocal reranked-file position',
        'structural_frontend':'preserved Java structural order','shared_ranking_kernel':True}},ordered

def positioned(node,start,end):
    node.lineno=start;node.end_lineno=end;node.col_offset=0;node.end_col_offset=0
    return node

def proxy_statement(kind,start,end):
    if kind=='If':node=ast.If(test=ast.Constant(True),body=[],orelse=[])
    elif kind=='For':node=ast.For(target=ast.Name(id='_',ctx=ast.Store()),iter=ast.Name(id='_',ctx=ast.Load()),body=[],orelse=[])
    elif kind=='While':node=ast.While(test=ast.Constant(True),body=[],orelse=[])
    elif kind=='Try':node=ast.Try(body=[],handlers=[],orelse=[],finalbody=[])
    elif kind=='ExceptHandler':node=ast.ExceptHandler(type=None,name=None,body=[])
    elif kind=='With':node=ast.With(items=[],body=[],type_comment=None)
    elif kind=='Match':node=ast.If(test=ast.Constant(True),body=[],orelse=[])
    else:node=ast.Expr(value=ast.Constant(None))
    return positioned(node,start,end)

def proxy_tree(bundle,file,source_lines):
    functions=[]
    for graph in bundle.local_graphs:
        method=bundle.methods[graph.method_index]
        if method.file!=file:continue
        proxies={i:proxy_statement(kind,start,end) for i,(kind,start,end,col) in enumerate(graph.nodes) if kind in COMPOUNDS}
        children=defaultdict(list)
        for i,(kind,start,end,col) in enumerate(graph.nodes):
            parents=[j for j in proxies if j!=i and graph.nodes[j][1]<=start<=end<=graph.nodes[j][2] and (graph.nodes[j][1],graph.nodes[j][2])!=(start,end)]
            parent=min(parents,key=lambda j:graph.nodes[j][2]-graph.nodes[j][1]) if parents else None
            node=proxies.get(i) or positioned(ast.Expr(value=ast.Constant(None)),start,end)
            children[parent].append(node)
        for i,node in proxies.items():node.body=sorted(children[i],key=lambda x:x.lineno)
        function=ast.FunctionDef(name=method.qualname,args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),
            body=sorted(children[None],key=lambda x:x.lineno),decorator_list=[],returns=None,type_comment=None,type_params=[])
        positioned(function,method.start,method.end);functions.append(function)
    return ast.Module(body=functions,type_ignores=[])

def java_visual_tokens(value):
    from pygments import lex
    from pygments.lexers import JavaLexer
    from pygments.styles import get_style_by_name
    style=get_style_by_name('vs');spans=[]
    for kind,part in lex(value,JavaLexer(stripnl=False)):
        part=part.replace('\r','').replace('\n','')
        if part:
            color=style.style_for_token(kind).get('color')
            spans.append((part,'#'+color if color else '#202020'))
    return spans or [(value,'#202020')]

@contextmanager
def source_frontend(bundle,repository):
    names=['parse_source_tree','_paper_visual_tokens','CONTROL_RE','EXIT_RE','EXCEPTION_RE']
    saved={name:getattr(statement,name) for name in names}
    cache={}
    def parse(root,file):
        if file not in cache:
            source=(Path(root)/file).read_text(encoding='utf-8',errors='replace');lines=source.splitlines()
            cache[file]=(proxy_tree(bundle,file,lines),source,lines)
        return cache[file]
    statement.parse_source_tree=parse
    statement._paper_visual_tokens=java_visual_tokens
    statement.CONTROL_RE=re.compile(r'^\s*(?:if|else|for|while|try|catch|finally|switch|case|assert|synchronized|do)\b')
    statement.EXIT_RE=re.compile(r'^\s*(?:return|throw|yield)\b')
    statement.EXCEPTION_RE=re.compile(r'\b(?:throw|catch|try|[A-Za-z_$][\w$]*(?:Error|Exception))\b')
    try:yield
    finally:
        for name,value in saved.items():setattr(statement,name,value)

def prepare_source_images(raw,repository,items,issue,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rendered=output/'rendered'/'source'
    functions=[]
    for rank,item in enumerate(items,1):
        i=int(item['method_index']);functions.append({'function_id':f'F{rank:02d}','function_rank':1,'method_index':i,'label':item['label']})
    bundle=shared_bundle(raw,[f['method_index'] for f in functions])
    with source_frontend(bundle,repository):
        all_candidates,selected=statement.build_statement_candidates(bundle,repository,functions,issue,40,10)
        # Scoring used equal priors. As in Python, assign display order only
        # afterwards so the layout does not change the selected statements.
        display={f['function_id']:n for n,f in enumerate(functions,1)}
        for candidate in all_candidates:candidate.function_rank=display[candidate.function_id]
        # Java abstract methods and empty method bodies can have no substantive
        # statements. The exact source must still appear under its F identifier.
        # Add a display-only anchor *after* scoring; it is never used to rank or
        # invent executable statements.
        render_candidates=list(all_candidates)
        represented={c.method_index for c in all_candidates}
        declaration_fallbacks=[]
        for function in functions:
            idx=function['method_index']
            if idx in represented:continue
            method=bundle.methods[idx]
            source,node=method_node(repository,method)
            body=node.child_by_field_name('body')
            substantive_children=[child for child in body.named_children
                if child.type not in {'line_comment','block_comment'}] if body is not None else []
            if substantive_children:
                raise ValueError('Candidate has a substantive body but no ranked statement: '+method.label)
            declaration=text(node,source)
            render_candidates.append(statement.StatementCandidate(
                id='display-only-'+function['function_id'],method_index=idx,
                function_rank=display[function['function_id']],function_id=function['function_id'],
                function_label=method.label,file=method.file,qualname=method.qualname,
                kind='Declaration',start=method.start,end=method.end,node_id=-1,
                text=declaration,definitions=(),uses=(),backward_ids=[],forward_ids=[],
                backward_text=[],forward_text=[],callee_methods=[],caller_methods=[]))
            declaration_fallbacks.append({'function_id':function['function_id'],'label':method.label,
                'reason':'Java declaration or empty body has no substantive statements; displayed verbatim without statement scoring'})
        # Use the shared selector and renderer, including its 2 anchors / 14 rows.
        blocks=[]
        def profile(frame,event,value):
            if event=='return' and frame.f_code.co_name=='render_source_context_function_panels':
                blocks.extend(frame.f_locals['blocks'][key] for key in frame.f_locals['order'])
        sys.setprofile(profile)
        try:paths=statement.render_source_context_function_panels(render_candidates,bundle,repository,rendered/'images',5,2,28,3600,14)
        finally:sys.setprofile(None)
        if not paths or len(blocks)!=len(items):raise ValueError('Every candidate must have a source block')
        from source_visibility import complete_panels
        images,repairs=complete_panels(blocks,rendered,statement)
    rows=[{'function_id':f['function_id'],'label':f['label'],'lines':[r['line'] for b in blocks if b['title'].startswith(f['function_id']+' ') for r in b['rows'] if not r.get('gap')]} for f in functions]
    return [Path(r['path']) for r in images],{'statements':[asdict(c) for c in all_candidates],'source_blocks':blocks,'selected_rows':rows,'visibility_repairs':repairs,'declaration_fallbacks':declaration_fallbacks}
