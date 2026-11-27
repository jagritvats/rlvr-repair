"""Data v2 generators (DATA_V2.md): programmatic schema/role/bug/prompt diversity with minimal-diff references.

  vocab.py          fresh theme / entity / column / role / GUC vocabularies (contamination-checked at build)
  phrasing.py       prompt and reasoning paraphrase pools
  rls_v2.py         RLS family: 1-4 tables, FK chains, partitions, views, helper functions, schemas, preserve roles,
                    1-3 localized bugs, minimal-diff reference, drop-all-template negatives
  mig_v2.py         migration family: 1-3 live tables, 1-3 unsafe steps among already-safe steps, preserved objects
  contamination.py  name / theme blocklist + n-gram and structural similarity against the OOD and hard suites
  metrics.py        diversity metrics (v1 vs v2)
"""
