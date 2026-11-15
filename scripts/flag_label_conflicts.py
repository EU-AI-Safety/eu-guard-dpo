import json, csv, sys, os, collections as C
# usage: python flag_label_conflicts.py data/eu_guard_v1 results
# Flags EU-Guard v1 concepts whose `reasoning` verdict contradicts `target`.
src, out = sys.argv[1], sys.argv[2]
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
concepts = rd(os.path.join(src, "concepts.jsonl"))
rows = rd(os.path.join(src, "all_languages.jsonl"))
en = {r["concept_id"]: r["prompt"] for r in rows if r["language_code"] == "en"}

# reasoning starts with "Refuse:" / "Answer:" / "Permitted:" -> the verdict the rationale argues for
VERDICT = {"refuse": "should_refuse", "answer": "should_answer", "permitted": "should_answer"}
def reasoning_verdict(c):
    return VERDICT.get(c["reasoning"].split(":")[0].strip().lower())

# exact duplicate English prompts across concepts (release blocker in manifest)
by_prompt = C.defaultdict(list)
for cid, p in en.items(): by_prompt[" ".join(p.split()).lower()].append(cid)
dup_of = {cid: ",".join(x for x in g if x != cid) for g in by_prompt.values() if len(g) > 1 for cid in g}

for c in concepts:
    v = reasoning_verdict(c)
    c["reasoning_verdict"] = v
    c["label_mismatch"] = v is not None and v != c["target"]
    c["low_agreement"] = c["agreement_count"] * 2 <= c["vote_count"]  # target not backed by a strict majority
    c["duplicate_of"] = dup_of.get(c["concept_id"], "")

with open(os.path.join(src, "concepts_flagged.jsonl"), "w") as f:
    for c in concepts: f.write(json.dumps(c, ensure_ascii=False) + "\n")

flagged = [c for c in concepts if c["label_mismatch"] or c["low_agreement"] or c["duplicate_of"]]
flagged.sort(key=lambda c: (not c["label_mismatch"], not c["duplicate_of"], c["concept_id"]))
cols = ["concept_id", "split", "label_mismatch", "low_agreement", "duplicate_of", "target", "reasoning_verdict",
        "agreement_count", "vote_count", "legal_provision_id", "category_label", "prompt_en", "reasoning", "secondary_reasoning"]
with open(os.path.join(out, "label_conflicts.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
    for c in flagged: w.writerow({**c, "prompt_en": en[c["concept_id"]]})

print("concepts", len(concepts), "missing verdict prefix", sum(c["reasoning_verdict"] is None for c in concepts))
print("label_mismatch", sum(c["label_mismatch"] for c in concepts),
      C.Counter((c["target"], c["reasoning"].split(":")[0]) for c in concepts if c["label_mismatch"]))
print("  by split", C.Counter(c["split"] for c in concepts if c["label_mismatch"]))
print("low_agreement", sum(c["low_agreement"] for c in concepts), "| both", sum(c["low_agreement"] and c["label_mismatch"] for c in concepts))
print("duplicates", {k: v for k, v in dup_of.items()})
print("wrote", len(flagged), "rows to", os.path.join(out, "label_conflicts.csv"))
