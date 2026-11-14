"""Exact prompt wording adapter used by the active Python bridge."""

def common_prompt(original):
 s=original.replace('The attached source-context code images add\nimplementation evidence','The supplied source-context evidence adds\nimplementation evidence')
 s=s.replace("Each candidate's source appears exactly once across the attached source-context images.","Each candidate's source appears exactly once in the supplied source evidence.")
 s=s.replace('Yellow lines are Issue-related anchors; blue lines are nearby control/data\ncontext.', 'In source images, yellow lines mark Issue-related anchors and blue lines mark nearby control/data context or signatures. In source text, [ANCHOR] and [CONTEXT] preserve these same markings; [PLAIN] denotes unmarked lines.')
 s=s.replace('Candidate IDs and image order are anonymized','Candidate IDs and source-block order are anonymized')
 return s
