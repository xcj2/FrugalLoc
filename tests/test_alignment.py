"""Offline checks of shared mathematics, neutral priors and Java source evidence."""
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import tempfile,unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/frugalloc/pipeline'))
import aligned_core as c

class AlignmentTests(unittest.TestCase):
    def test_global_local_fusion_matches_formula(self):
        methods=[c.MethodRecord('A.a()','a.java','A.a','a()',1,2,2),c.MethodRecord('A.b()','a.java','A.b','b()',3,4,2),c.MethodRecord('B.c()','b.java','B.c','c()',1,2,2)]
        bundle=c.GraphBundle('test','test',methods,{},c.TypedGraph(),[],{})
        result=c.ranker._rank_all(bundle,{0,1,2},[0,1,2],[2,1,0],{0:.1,1:.2,2:.3},{},{},25,file_local_rrf=True,file_local_rrf_offset=5)
        row=next(x for x in result if x['method_index']==0)
        expected=.5*((1/26+1/28)+(6/26)*(1/6+1/7))
        self.assertAlmostEqual(row['hierarchical_rrf_score'],expected)

    def test_behavior_kernel_uses_generated_mode_and_wrapper_penalty(self):
        profile=SimpleNamespace(tags=Counter({'raise':2,'return_value':1}),wrapper_only=False)
        exception=c.ranker._behavior_compatibility(profile,SimpleNamespace(mode='exception'))
        returned=c.ranker._behavior_compatibility(profile,SimpleNamespace(mode='wrong_return'))
        self.assertEqual(exception,6);self.assertEqual(returned,1)
        profile.wrapper_only=True
        self.assertEqual(c.ranker._behavior_compatibility(profile,SimpleNamespace(mode='exception')),4)

    def fixture(self):
        tmp=tempfile.TemporaryDirectory();root=Path(tmp.name)
        lines=['class A {','  int f(int x) {','    if (x < 0) {','      return magicNeedle(x);','    }','    return x;','  }','}']
        (root/'A.java').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        raw={'instance_id':'fixture','methods':[{'label':'A.java::A.f(int)','file':'A.java','qualname':'A.f','signature':'f(int)','start':2,'end':7,'lines':6}],
             'repository_graph':{'edges':{}},'local_graphs':[{'nodes':[['if_statement',3,5,-1],['return_statement',4,4,0],['return_statement',6,6,-1]],
             'ast_edges':[[0,1]],'cfg_edges':[[0,1],[1,2]],'cdg_edges':[[0,1]],'ddg_edges':[],
             'statement_text':{'0':'if (x < 0) { return magicNeedle(x); }','1':'return magicNeedle(x);','2':'return x;'},'definitions':{},'uses':{}}]}
        return tmp,root,raw

    def test_java_control_header_does_not_inherit_body_terms(self):
        tmp,root,raw=self.fixture()
        try:
            bundle=c.shared_bundle(raw,[0])
            with c.source_frontend(bundle,root):
                all_rows,_=c.statement.build_statement_candidates(bundle,root,[{'method_index':0,'function_id':'F01','function_rank':1}],'magicNeedle',40,10)
            guard=next(x for x in all_rows if x.kind=='If')
            self.assertNotIn('magicNeedle',guard.text)
            self.assertEqual(guard.lexical_score,0)
            self.assertTrue(any('magicNeedle' in x.text for x in all_rows if x.kind=='Return'))
            self.assertTrue(all(x.function_prior==1 for x in all_rows))
        finally:tmp.cleanup()

    def test_java_ast_frontend_counts_return_call(self):
        tmp,root,raw=self.fixture()
        try:
            record=c.shared_bundle(raw).methods[0]
            document,profile=c.method_document_and_profile(root,record,0)
            self.assertEqual(profile.tags['return_value'],2)
            self.assertEqual(profile.tags['return_call'],1)
            self.assertGreater(document['return'],0)
            self.assertFalse(profile.wrapper_only)
        finally:tmp.cleanup()

if __name__=='__main__':unittest.main(verbosity=2)
