"""'Oracle' doc selection for the elephant test: a hand-written CONCEPT query per task theme (template_id), written
from the theme/bug name only (never from reference patches), retrieved with the same BM25 index.

This is privileged (it knows which Postgres concept the task hinges on), so it is an UPPER BOUND on what doc text in
context can do for the model, not a deployable method. If even this does not help, docs-in-context is dead for the
4B model regardless of retriever quality.
"""
from __future__ import annotations

GOLD_QUERY = {
    # ---- OOD-45 (data/pg_rls_migrations_ood) ----
    "ood:preserve": "multiple permissive policies combined OR policy applies to role TO separate policy per role "
                    "INSERT WITH CHECK new rows expression",
    "ood:permres": "permissive policies combined using OR restrictive policies combined using AND AS RESTRICTIVE "
                   "at least one permissive policy",
    "ood:viewleak": "view security_invoker privileges of view owner underlying base relations row level security "
                    "checked against owner",
    "ood:viewowner": "view security_invoker owner of view table owner bypass row level security underlying table",
    "ood:forceowner": "table owner not subject to row security FORCE ROW LEVEL SECURITY owner bypass",
    "ood:definer": "SECURITY DEFINER function executed with privileges of owner SECURITY INVOKER REVOKE EXECUTE "
                   "FROM PUBLIC writing security definer functions safely",
    "ood:matview": "materialized view privileges GRANT SELECT REVOKE FROM PUBLIC row level security not applied "
                   "materialized view",
    "ood:upsert": "INSERT ON CONFLICT DO UPDATE requires UPDATE privilege UPDATE policy SELECT policy existing row",
    "ood:usingcheck": "UPDATE policy USING expression existing rows WITH CHECK expression new rows WITH CHECK "
                      "defaults to USING",
    "ood:fkattach": "WITH CHECK expression new row EXISTS subquery referenced table foreign key referential "
                    "integrity checks bypass row security",
    "ood:mig:fk": "foreign key referenced columns must be primary key or unique constraint ADD CONSTRAINT UNIQUE "
                  "USING INDEX CREATE UNIQUE INDEX CONCURRENTLY NOT VALID VALIDATE CONSTRAINT",
    "ood:mig:notnull": "SET NOT NULL scan whole table CHECK IS NOT NULL constraint NOT VALID VALIDATE CONSTRAINT "
                       "skip scan lock",
    "ood:mig:composite": "ADD COLUMN volatile default rewrite table unique index CONCURRENTLY ADD CONSTRAINT USING "
                         "INDEX NOT VALID CHECK",
    "ood:mig:trap": "SET DATA TYPE rewrite table binary coercible varchar length increase no rewrite index "
                    "CONCURRENTLY",
    "ood:mig:pattern": "CREATE UNIQUE INDEX CONCURRENTLY partial index WHERE expression index ADD PRIMARY KEY USING "
                       "INDEX NOT VALID CHECK VALIDATE",
    # ---- hard-40 (data/pg_rls_migrations_ood_hard) ----
    "oodh:multi:colpriv": "column privileges GRANT UPDATE column list REVOKE column privilege table-level privilege "
                          "remains granted",
    "oodh:multi:publicpriv": "privileges granted to PUBLIC all roles REVOKE FROM PUBLIC revoking from role does not "
                             "affect PUBLIC column privileges",
    "oodh:multi:guests": "infinite recursion policy expression subquery table policies security definer function",
    "oodh:multi:archived": "policy subquery on another table row security policies of that table applied user "
                           "running query",
    "oodh:multi:delegation": "policy expression subquery privileges of user running query SELECT privilege table "
                             "referenced in policy",
    "oodh:multi:subqpriv": "policy subquery requires SELECT privilege on referenced table enable row level security "
                           "helper table",
    "oodh:multi:svcowner": "FORCE ROW LEVEL SECURITY table owner subject to policies owner role",
    "oodh:multi:topublic": "policy default role PUBLIC TO role UPDATE requires SELECT policy column privileges",
    "oodh:multi:desklist": "current_setting missing_ok string_to_array ANY array comparison",
    "oodh:multi:guardpub": "restrictive policy combined AND permissive policies OR INSERT WITH CHECK true",
    "oodh:multi:readonly": "DELETE policy only USING no WITH CHECK INSERT policy restrictive policy append only",
    "oodh:multi:returning": "RETURNING requires SELECT policy rows returned SELECT rights INSERT UPDATE",
    "oodh:multi:webform": "policy FOR ALL role anon INSERT WITH CHECK column privileges GRANT INSERT column list",
    "oodh:xobj:grant-chain": "WITH GRANT OPTION REVOKE GRANT OPTION FOR CASCADE dependent privileges view owner",
    "oodh:xobj:partition-parent": "partitioned table row security policies parent queries partitions UPDATE row "
                                  "movement partition trigger",
    "oodh:xobj:trigger-counter": "UPDATE requires SELECT policy row security trigger table enable row level security",
    "oodh:xobj:trigger-cascade": "SECURITY DEFINER trigger function privileges of owner bypass row security trigger",
    "oodh:xobj:trigger-depth": "SELECT FOR UPDATE requires UPDATE privilege row level lock policy trigger",
    "oodh:xobj:view-insteadof": "INSTEAD OF trigger view SECURITY DEFINER function security_invoker view owner",
    "oodh:xobj:view-updatable": "automatically updatable view security_invoker nested view privileges column "
                                "UPDATE WITH CHECK OPTION",
    "oodh:xobj:view-policyref": "policy references view privileges of view owner security_invoker GRANT PUBLIC",
    "oodh:xobj:view-barrier": "security_barrier view LEAKPROOF function leak information row security",
    "oodh:xobj:seq-grants": "sequence USAGE privilege nextval GRANT USAGE ON SEQUENCE REVOKE FROM PUBLIC",
    "oodh:xobj:fk-cascade": "foreign key ON DELETE CASCADE referential actions bypass row security policies",
    "oodh:xobj:func-apikey": "function in policy reads table row security current_setting SECURITY DEFINER STABLE",
    "oodh:xobj:func-overload": "function overloading argument types resolution varchar text policy function",
    "oodh:mig:part": "partitioned table CREATE INDEX ON ONLY ALTER INDEX ATTACH PARTITION unique constraint "
                     "partition key CHECK constraint partitions NULLS NOT DISTINCT",
    "oodh:mig:expand": "trigger BEFORE INSERT OR UPDATE FOR EACH ROW NEW assignment triggers fire alphabetical "
                       "order by name NOT VALID CHECK",
    "oodh:mig:cons": "CHECK constraint NOT VALID existing rows not checked VALIDATE CONSTRAINT foreign key ON DELETE "
                     "SET DEFAULT column list",
    "oodh:mig:cidx": "CREATE UNIQUE INDEX CONCURRENTLY ADD CONSTRAINT PRIMARY KEY UNIQUE USING INDEX DEFERRABLE "
                     "INITIALLY DEFERRED dependent foreign keys",
}


def gold_query(task: dict) -> str | None:
    return GOLD_QUERY.get(task.get("template_id", ""))
