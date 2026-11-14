import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
PKG=ROOT/'src/frugalloc'

class OfflineChecks(unittest.TestCase):
    def test_ranking_contract(self):
        sys.path.insert(0,str(PKG/'pipeline'))
        from ranking_only_review_contract import validate_response
        ids=[f'F{i:02d}' for i in range(1,11)]
        self.assertEqual(validate_response(json.dumps({'ranked_candidate_ids':ids}),ids),ids)
        for bad in [ids[:-1],ids[:-1]+[ids[0]],ids[:-1]+['E01']]:
            with self.assertRaises(ValueError):validate_response(json.dumps({'ranked_candidate_ids':bad}),ids)

    def test_java_parser_and_local_ranking(self):
        sys.path.insert(0,str(PKG/'engines/java'))
        import java_current_static as java
        with tempfile.TemporaryDirectory(prefix='frugalloc-java-test-') as t:
            repo=Path(t)/'repo';repo.mkdir()
            (repo/'Example.java').write_text('class Example { String name; String format(String value) { if (value == null) return ""; return value; } }',encoding='utf-8')
            row={'instance_id':'example__java-1','repo':'example/java','base_commit':'0'*40,'problem_statement':'format returns the wrong value when value is null','patch':'diff --git a/Example.java b/Example.java\n--- a/Example.java\n+++ b/Example.java\n@@ -1 +1 @@\n-class Example {}\n+class Example {}\n'}
            out=Path(t)/'analysis'
            java.analyze_instance(row,repo,out)
            self.assertTrue((out/'file_static_record.json').is_file())
            self.assertTrue((out/'function_static_record.json').is_file())

    def test_python_static_end_to_end_without_api(self):
        with tempfile.TemporaryDirectory(prefix='frugalloc-python-test-') as t:
            root=Path(t);repo=root/'local';repo.mkdir()
            text='def format_value(value):\n    if value is None:\n        return ""\n    return str(value)\n'
            (repo/'formatter.py').write_text(text,encoding='utf-8')
            def git(*args):return subprocess.run(['git','-C',str(repo),*args],check=True,capture_output=True)
            git('init');git('add','formatter.py');git('-c','user.name=Offline test','-c','user.email=offline-test@example.invalid','commit','-m','fixture')
            commit=git('rev-parse','HEAD').stdout.decode().strip()
            row={'instance_id':'example__demo-1','repo':'example/demo','base_commit':commit,'problem_statement':'format_value returns the wrong string when value is None in formatter.py','patch':'diff --git a/formatter.py b/formatter.py\n--- a/formatter.py\n+++ b/formatter.py\n@@ -3 +3 @@\n-        return ""\n+        return "none"\n'}
            ds=root/'data.jsonl';ds.write_text(json.dumps(row)+'\n',encoding='utf-8')
            env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',FRUGALLOC_OFFLINE='1')
            env.pop('OPENAI_API_KEY',None)
            prepared=subprocess.run([sys.executable,'-m','frugalloc','prepare','--dataset',str(ds),'--repo-cache',str(root/'cache/repos'),'--local-repo',str(repo)],env=env,capture_output=True,text=True,encoding='utf-8')
            self.assertEqual(prepared.returncode,0,prepared.stderr)
            plan=subprocess.run([sys.executable,'-m','frugalloc','plan','--dataset',str(ds),'--repo-cache',str(root/'cache/repos'),'--output',str(root/'run')],env=env,capture_output=True,text=True,encoding='utf-8')
            self.assertEqual(plan.returncode,0,plan.stderr)
            planned=json.loads(plan.stdout)
            self.assertEqual([x[0] for x in planned['plan'][row['instance_id']]],['static','file','semantic','fusion','text','codegraph'])
            self.assertFalse((root/'run').exists())
            rowfile=root/'row.json';rowfile.write_text(json.dumps(row),encoding='utf-8')
            env.update(COST_CONTEXT=json.dumps({'instance_id':row['instance_id'],'stage':'static'}),COST_LANGUAGE='python',COST_LEDGER=str(root/'requests.jsonl'),COST_ROW=str(rowfile),COST_REPO_CACHE=str(root/'cache/repos'))
            cmd=[sys.executable,str(PKG/'pipeline/bootstrap.py'),str(PKG/'engines/python'),str(PKG/'pipeline/prepare_static.py'),'--row',str(rowfile),'--graph-cache',str(root/'graph'),'--repo-cache',str(root/'cache/repos'),'--output-dir',str(root/'static'),'--profile','v4']
            static=subprocess.run(cmd,input='offline-placeholder\n',env=env,capture_output=True,text=True,encoding='utf-8')
            self.assertEqual(static.returncode,0,static.stderr)
            records=[json.loads(x) for x in (root/'static/records.jsonl').read_text(encoding='utf-8').splitlines() if x]
            self.assertEqual(len(records),1)
            self.assertIn('formatter.py',records[0].get('candidate_topk',records[0].get('candidate_order',[])))
            self.assertFalse((root/'requests.jsonl').exists(), 'Static analysis unexpectedly created API request records')

if __name__=='__main__':unittest.main()
