"""Keep the existing query call and Java structural ranking for alignment."""
import java_function_semantic_fusion as semantic
from java_current_static import rank_functions

def structure(methods,issue,file_order,relations,evidence):
    # align_ranking consumes this exact candidate set and v5 structural ranks.
    return rank_functions(methods,issue,file_order,relations)

semantic.semantic_rerank=structure
if __name__=='__main__':raise SystemExit(semantic.main())
