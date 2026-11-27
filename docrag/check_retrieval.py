"""CPU check of retrieval: gold (concept-query) top-k vs prompt-query top-k per task; prints overlap + samples."""
import json, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from docrag.retrieve import BM25, load_chunks, query_from_prompt, tokenize, augment
from docrag.gold import gold_query

def main():
    t0 = time.time(); cs = load_chunks(); bm = BM25(cs); tb = time.time() - t0
    files = {"ood": "data/pg_rls_migrations_ood/ood.jsonl", "hard": "data/pg_rls_migrations_ood_hard/ood_hard.jsonl"}
    rep = {"index_build_s": round(tb, 2), "chunks": len(cs)}
    show = set(sys.argv[1:])
    for split, f in files.items():
        ts = [json.loads(l) for l in open(f, encoding="utf-8")]
        hit1 = hitany = miss_gold = 0; plen = []
        for t in ts:
            gq = gold_query(t)
            if not gq: miss_gold += 1; continue
            g = [c["id"] for c in bm.top(tokenize(gq), 4)]
            p = [c["id"] for c in bm.top(query_from_prompt(t["prompt"]), 4)]
            hit1 += g[0] in p; hitany += bool(set(g) & set(p))
            plen.append(len(augment(t["prompt"], bm.top(tokenize(gq), 4)).split()))
            if t["template_id"] in show:
                print("==", t["id"], "\n  gold:", g, "\n  prompt:", p)
        rep[split] = {"n": len(ts), "no_gold_query": miss_gold, "gold_top1_in_prompt_top4": hit1,
                      "any_gold_top4_in_prompt_top4": hitany, "aug_prompt_words_max": max(plen)}
    print(json.dumps(rep, indent=1))

main()
