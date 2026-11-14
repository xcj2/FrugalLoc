"""Frozen fusion-only review prompt used by the function-reranking ablation."""
import re

def build_fusion_prompt(legacy, anonymous_to_real, reference_cards, relation_ids=()):
    text = legacy.replace('\r\n', '\n')
    issue = text.split('\nISSUE:\n', 1)[1].split('\nALLOWED ANONYMOUS IDS:', 1)[0].strip()
    order_text = text.split('\nPRELIMINARY FUSION ORDER:\n', 1)[1].split('\nCOMPLETE FUNCTION DETAILS:', 1)[0]
    order = re.findall(r'\bF\d+\b', order_text)
    allowed = sorted(anonymous_to_real)
    if len(order) != len(allowed) or set(order) != set(allowed):
        raise ValueError('Preliminary order must be an exact candidate permutation')
    cards = [line for line in text.split('\nCOMPLETE FUNCTION DETAILS:\n', 1)[1].splitlines() if line.strip()]
    if {line.split('|', 1)[0] for line in cards} != set(allowed):
        raise ValueError('Complete candidate cards are missing or duplicated')
    names = dict(re.findall(r'^(C\d+)\|fn=([^|\n]+)', reference_cards, re.M))
    to_anon = {v: k for k, v in anonymous_to_real.items()}
    all_refs = set()
    literal_C_tokens = set()
    for line in cards:
        relation_field = line.partition('|within_shortlist=')[2]
        all_refs.update(re.findall(r'\bC\d+\b', relation_field))
        # C89/C99 and symbolic constants can be genuine source-code literals.
        # Candidate references belong to the explicit relation field only.
        literal_C_tokens.update(re.findall(r'\bC\d+\b', line.partition('|within_shortlist=')[0]))
    external = sorted(all_refs-set(to_anon), key=lambda x: int(x[1:]))
    if any(x not in names for x in external):
        raise ValueError('External relation references must resolve to saved candidate names')
    external_ids = {old: f'E{i:02d}' for i, old in enumerate(external, 1)}
    mapped = []
    for line in cards:
        head, sep, refs = line.partition('|within_shortlist=')
        head = head.replace('|candidate_rank=', '|local_retrieval_rank=')
        if sep:
            refs = re.sub(r'\bC\d+\b', lambda m: to_anon.get(m.group(), external_ids.get(m.group())), refs)
            head += '|relations_in_text_pool=' + refs
        mapped.append(head)
    if any(re.search(r'\bC\d+\b', line.partition('|relations_in_text_pool=')[2]) for line in mapped):
        raise ValueError('Unresolved relation identifier after alignment')
    legend = '\n'.join(f'{external_ids[old]}|fn={names[old]}' for old in external) or '[none]'
    relation_ids = sorted(set(relation_ids))
    user = f'''Review the same {len(allowed)} shortlisted functions using the attached source panels and relation graph.
All F IDs are aligned across the source panels, graph, and candidate cards.
local_retrieval_rank and PRELIMINARY FUSION ORDER come from local semantic--structural fusion.
There is no model-generated text-stage ranking or rationale.
relations_in_text_pool describes the earlier candidate pool.
Its E references are external context, named in the legend, not additional
ranking candidates. The supplied graph covers the F shortlist only.

ISSUE:
{issue}

ALLOWED CANDIDATE IDS:
{', '.join(allowed)}

PRELIMINARY FUSION ORDER:
{', '.join(order)}

COMPLETE FUNCTION DETAILS:
{chr(10).join(mapped)}

EXTERNAL CONTEXT LEGEND:
{legend}

RELATION IDS IN SUPPLIED GRAPH:
{', '.join(relation_ids) if relation_ids else '[none]'}

OUTPUT:
Return the complete {len(allowed)}-ID permutation and concise Top1 basis using the
required JSON schema. Put the ranking first. Do not output the reasoning process.
'''
    return user, {'candidate_count': len(allowed), 'source_C_references': sum(len(re.findall(r'\bC\d+\b', x)) for x in cards),
        'mapped_F_references': len(all_refs & set(to_anon)), 'external_context_mapping': {external_ids[x]: names[x] for x in external},
        'unresolved_C_references_in_cards': 0, 'preliminary_order': order,
        'source_C_literal_tokens_preserved': sorted(literal_C_tokens),
        'issue_unchanged': True, 'text_stage_rationale_present': False,
        'old_characters': len(legacy), 'new_user_characters': len(user),
        'allowed_relation_ids': relation_ids}
