import json,os,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
PKG=ROOT/'src/frugalloc';sys.path.insert(0,str(PKG/'pipeline'))
from frugalloc.pipeline.model_profiles import request_parameters,resolve_profile
from frugalloc.review_experiments import freeze_review,checked_inputs,replay_review

class ExperimentChecks(unittest.TestCase):
    def test_gpt_non_streaming_transport_preserves_text_and_usage(self):
        from frugalloc.pipeline.model_profiles import wrap_create
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"), finish_reason="stop")],
            model="gpt-6.2-sol", usage=SimpleNamespace(total_tokens=123))
        def create(resource, **params):
            self.assertIs(params["stream"], False)
            self.assertNotIn("stream_options", params)
            self.assertEqual(params["reasoning_effort"], "low")
            return response
        call = wrap_create(create, "gpt-low")
        with call(None, model=response.model, stream=True, stream_options={"include_usage": True}) as stream:
            chunk, = stream
            self.assertEqual(chunk.choices[0].delta.content, "answer")
            self.assertIs(chunk.usage, response.usage)
        self.assertIs(call(None, model=response.model, stream=False), response)

    def test_paper_model_wire_parameters(self):
        original={'model':'qwen3.8-flash','temperature':0,'max_completion_tokens':1280,
            'extra_body':{'enable_thinking':False,'thinking_budget':0},'messages':[{'role':'user','content':'unchanged'}]}
        self.assertEqual(request_parameters(original,'qwen'),original)
        gpt=request_parameters(dict(original,model='gpt-6.2-sol'),'gpt-low')
        self.assertEqual(gpt['messages'],original['messages']);self.assertEqual(gpt['reasoning_effort'],'low')
        self.assertEqual(gpt['max_completion_tokens'],4096)
        self.assertNotIn('temperature',gpt);self.assertNotIn('extra_body',gpt)
        ds=request_parameters(dict(original,model='deepseek-flash'),'deepseek-disabled')
        self.assertEqual(ds['messages'],original['messages']);self.assertEqual(ds['max_tokens'],1280)
        self.assertEqual(ds['extra_body'],{'thinking':{'type':'disabled'}})
        self.assertNotIn('max_completion_tokens',ds)
        self.assertEqual(original['extra_body'],{'enable_thinking':False,'thinking_budget':0})
        with self.assertRaises(ValueError):resolve_profile('gpt-6.2-sol','qwen')

    def args(self,variant='complete',language='python'):
        import runner
        return SimpleNamespace(language=language,variant=variant,repo_cache=Path('repos'),dataset_name='SWE-bench/SWE-bench_Lite',
            model='qwen3.8-flash',api_base='https://example.invalid/v1',static_profile='v4',adapter=PKG/'engines/python',
            compact_script=PKG/'engines/fusion/apply_function_compact_v2_fileprior.py',java_adapter=PKG/'engines/java',java_repo_root=Path('java'))

    def test_stage_plans_preserve_primary_and_omit_components(self):
        import runner
        root=Path('dry-run')
        complete=runner.public_stages(self.args(),root)
        self.assertEqual([n for n,_,_ in complete],['static','file','semantic','fusion','text','codegraph'])
        self.assertEqual(complete[-1][1],str(PKG/'pipeline/review_stage.py'))
        java=runner.public_stages(self.args(language='java'),root)
        self.assertTrue(java[-1][1].endswith('aligned_codegraph_stage.py'))
        self.assertTrue(java[3][1].endswith('aligned_fusion_stage.py'))
        without=runner.public_stages(self.args('without-file'),root)
        self.assertTrue(without[1][1].endswith('prepare_variant.py'))
        self.assertIn('--bypass-file-hierarchy',without[2][2])
        self.assertIn('hierarchical-compact-v2',without[2][2])
        self.assertTrue(without[3][1].endswith('prepare_variant.py'))
        no_text=runner.public_stages(self.args('without-function-reranking'),root)
        self.assertTrue(no_text[4][1].endswith('function_details_stage.py'))
        self.assertIn('--without-function-text-reranking',no_text[-1][2])
        self.assertNotIn('codegraph',[n for n,_,_ in runner.public_stages(self.args('without-multimodal'),root)])

    def test_no_file_scope_does_not_supply_a_file_order(self):
        from prepare_variant import transform
        r=transform({'instance_id':'example__test-1','candidate_topk':['a.py','b.py']},'scope')
        self.assertEqual(r['file_order'],[]);self.assertFalse(r['file_reranker_called'])
        with self.assertRaises(ValueError):transform({'instance_id':'x','bypass_file_hierarchy':False},'keep-ranking')

    def test_frozen_bundle_preserves_bytes_ids_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'saved';source.mkdir()
            prompt=source/'prompt.txt';prompt.write_text('Frozen input, not regenerated.\n',encoding='utf-8')
            image=source/'image.png';image.write_bytes(b'fixture image bytes')
            ids=[f'F{k:02d}' for k in range(1,11)]
            reference=source/'result.json';reference.write_text(json.dumps({'ranked_candidate_ids':list(reversed(ids)),
                'ranked_function_labels':['function-'+x for x in reversed(ids)]}),encoding='utf-8')
            (source/'plan.json').write_text(json.dumps({'model':'gpt-6.2-sol','jobs':[{'instance_id':'example__test-1','cohort':'lite',
                'prompt_file':str(prompt),'images':[str(image)],'reference':str(reference)}]}),encoding='utf-8')
            output=root/'frozen';summary=freeze_review(source,output,'gpt-6.2-sol')
            self.assertEqual(summary['model_calls'],0)
            frozen=checked_inputs(output,'gpt-6.2-sol');j=frozen['jobs'][0]
            self.assertEqual((output/j['prompt']).read_bytes(),prompt.read_bytes())
            self.assertEqual((output/j['images'][0]).read_bytes(),image.read_bytes())
            self.assertEqual(j['function_labels']['F01'],'function-F01')
            args=SimpleNamespace(inputs=output,output=root/'new',model='gpt-6.2-sol',model_profile=None,api_base=None,execute=False)
            self.assertTrue(replay_review(args)['dry_run']);self.assertFalse(args.output.exists())
            with self.assertRaises(ValueError):checked_inputs(output,'deepseek-flash')
            (output/j['images'][0]).write_bytes(b'changed')
            with self.assertRaises(ValueError):checked_inputs(output,'gpt-6.2-sol')

    def test_offline_guard_precedes_any_replay_client(self):
        with patch('frugalloc.review_experiments.checked_inputs',return_value={'jobs':[]}):
            with tempfile.TemporaryDirectory() as temp,patch.dict(os.environ,{'FRUGALLOC_OFFLINE':'1'}):
                args=SimpleNamespace(inputs=Path(temp),output=Path(temp)/'new',model='qwen3.8-flash',model_profile=None,api_base=None,execute=True)
                with self.assertRaises(ValueError):replay_review(args)
                self.assertFalse(args.output.exists())

if __name__=='__main__':unittest.main()
