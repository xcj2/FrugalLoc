"""Offline verification of archived LocAgent responses. No models or labels used."""
import argparse, ast, collections, difflib, gc, hashlib, json, logging, pickle, re
from pathlib import Path

PARSER = 'a5bbbdd7dff4215f6408abd5b345bde650cfe54c4167fa5e58289ad74ce37355'
SEARCH = '08fd1194136885eee1ec93abf223cccdb2d6c1605019e4607e61af5b05e2316d'
BEFORE = "        # if not nid.startswith(file_path) or ':' not in nid:\n        #     continue"
AFTER = "        if not nid.startswith(file_path + ':'):\n            continue"

class Nodes(dict):
    def __call__(self):
        return iter(self)

class Graph:
    def __contains__(self, k):
        return k in self.nodes

class ArchiveReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("networkx."):
            return Graph
        raise pickle.UnpicklingError((module, name))

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def checked_source(p, digest):
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected source revision {p}")
    return p.read_text(encoding="utf8")

def parser(src, search):
    # Use the original node methods with a read-only interface to archived graph nodes.
    # Variable lookup is disabled in both conditions. Its CST output is unused.
    scope = dict(re=re, logging=logging, collections=collections, Counter=collections.Counter,
                 defaultdict=collections.defaultdict, VALID_EDGE_TYPES=(), NODE_TYPE_FUNCTION="function",
                 NODE_TYPE_FILE="file", NODE_TYPE_CLASS="class", VALID_NODE_TYPES=("file","function","class","directory"),
                 parse_global_var_from_code=lambda code: None)
    tree = ast.parse(search)
    tree.body = [n for n in tree.body if getattr(n,"name","") in ("is_test_file","RepoEntitySearcher","wrap_code_snippet")]
    for node in tree.body:
        if isinstance(node,ast.ClassDef):
            node.body = [n for n in node.body if getattr(n,"name","") in ("__init__","global_name_dict","get_node_data","has_node","get_all_nodes_by_type")]
    exec(compile(tree,"traverse_graph.py","exec"),scope)
    tree = ast.parse(src)
    tree.body = [n for n in tree.body if isinstance(n,ast.FunctionDef)]
    fn = next(n for n in tree.body if n.name=="get_loc_results_from_raw_outputs")
    # Supply the already-loaded graph in the instance_id argument.
    assert fn.body[0].targets[0].id == "G"
    fn.body[0].value = ast.Name(id="instance_id",ctx=ast.Load())
    exec(compile(ast.fix_missing_locations(tree),"process_output.py","exec"),scope)
    return scope

def one(row,batch,parsers):
    k = row['instance_id']
    ds = row['cohort']
    root = batch/'runs'/ds/k/Path(row['selected_output']).name
    hashes = read(root/'manifest.json')['source_sha256']
    assert any(a.endswith('/util/process_output.py') and b==PARSER for a,b in hashes.items()), k
    folder = root/'instances'/k
    loc = folder/'location'
    x = read(loc/'loc_outputs.jsonl')
    y = read(loc/'merged_loc_outputs_mrr.jsonl')
    assert x['instance_id']==y['instance_id']==k
    assert read(loc/'args.json')['ranking_method']=='mrr'
    with (folder/'indexes'/'graph'/(k+'.pkl')).open('rb') as fp:
        nodes = ArchiveReader(fp).load()._node
    result = dict(instance_id=k,cohort=ds)
    for version,mod in parsers.items():
        g = Graph()
        g.nodes = Nodes((u,v.copy()) for u,v in nodes.items())
        f,m,e = mod['get_loc_results_from_raw_outputs'](g,x['raw_output_loc'])
        merged = mod['merge_sample_locations'](f,m,e,ranking_method='mrr')
        assert f==x['found_files'] and merged[0]==y['found_files'],(k,'files')
        if version=='original':
            assert e==x['found_entities'] and merged[2]==y['found_entities'], (k,'functions',e,x['found_entities'])
        result[version]=[u.replace(':','::',1) for u in merged[2]]
    return result

if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('source',type=Path)
    cli.add_argument('batch',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    old = checked_source(args.source/'util/process_output.py',PARSER)
    search = checked_source(args.source/'dependency_graph/traverse_graph.py',SEARCH)
    assert old.count(BEFORE)==1
    new = old.replace(BEFORE, AFTER)
    args.out.mkdir(exist_ok=True,parents=True)
    patch = difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile="a/util/process_output.py",tofile="b/util/process_output.py")
    (args.out/'locagent.patch').write_bytes(''.join(patch).encode())
    parsers = dict(original=parser(old,search),corrected=parser(new,search))
    rows = read(args.batch/'case_records.json')
    with (args.out/'replayed.jsonl').open('w',encoding='utf8') as out:
        for i,row in enumerate(rows,1):
            print(json.dumps(one(row,args.batch,parsers)),file=out,flush=True)
            gc.collect()
            if i%10==0: print(i,flush=True)
