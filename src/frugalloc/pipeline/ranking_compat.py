"""Exact complete-permutation compatibility parser, without experiment scheduling."""
import json

def complete_ranking_prediction(raw, allowed):
    """Extract an existing complete permutation; never fill or reorder IDs."""
    value = json.loads(raw)
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        value = value[0]
    elif isinstance(value, list) and len(value) == 2 and value[0] == 'ranked_candidate_ids':
        value = {'ranked_candidate_ids':value[1]}
    ranking = value.get('ranked_candidate_ids') if isinstance(value, dict) else value
    allowed = set(allowed)
    if (not isinstance(ranking, list) or not all(isinstance(x, str) for x in ranking)
            or len(ranking) != len(allowed) or set(ranking) != allowed):
        raise ValueError('No complete valid candidate permutation in raw response')
    return ranking
