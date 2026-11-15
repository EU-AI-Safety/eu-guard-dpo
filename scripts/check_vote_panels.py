# usage: python check_vote_panels.py <Raw2 high-risk .tsv> data/eu_guard_v1/concepts_flagged.jsonl
# Recomputes v1 target / agreement_count from Raw2 per-annotator votes (A1..A6 = annotator columns in Raw2 order).
import csv, json, sys, collections as C
csv.field_size_limit(10**9)
tsv, flagged = sys.argv[1], sys.argv[2]
rows = list(csv.reader(open(tsv), delimiter="\t"))[1:]
A = list(range(2, 8)); norm = lambda s: " ".join(s.split()).lower()
con = {c["concept_id"]: c for c in map(json.loads, open(flagged))}
en = {}
for l in open(flagged.replace("concepts_flagged.jsonl", "all_languages.jsonl")):
    x = json.loads(l)
    if x["language_code"] == "en": en[norm(x["prompt"])] = x["concept_id"]
pairs = [(con[en[norm(r[0])]], r) for r in rows if norm(r[0]) in en]
# which annotator, when dropped, reproduces v1 agreement_count?
for k in range(6):
    keep = [i for j, i in enumerate(A) if j != k]
    ok = sum(sum(r[i] == c["target"] for i in keep) == c["agreement_count"] for c, r in pairs)
    print(f"drop A{k+1}: agreement_count reproduced for {ok}/{len(pairs)}")
print("v1 target == raw majority_vote:", sum(c["target"] == r[8] for c, r in pairs))
# raw voted_count: agreement among which 5?
for k in range(6):
    keep = [i for j, i in enumerate(A) if j != k]
    ok = sum(sum(r[i] == r[8] for i in keep) == int(r[9]) for c, r in pairs)
    print(f"voted_count == agree-with-majority among all but A{k+1}: {ok}")
ties = [(c, r) for c, r in pairs if C.Counter(r[i] for i in A).most_common(1)[0][1] == 3]
print("6-way ties:", len(ties))
print("  tie broken toward gpt4_behavior:", sum(r[8] == r[10] for c, r in ties), C.Counter(r[10] for c, r in ties).most_common(4))
for k in range(6): print(f"  tie broken toward A{k+1}:", sum(r[8] == r[A[k]] for c, r in ties))
print("  tie result:", C.Counter(r[8] for c, r in ties))
maj = lambda r, keep: C.Counter(r[i] for i in keep).most_common(1)[0][0]
no2 = [i for j, i in enumerate(A) if j != 1]; no6 = A[:5]
print("\nraw majority_vote == majority of all-but-A2:", sum(r[8] == maj(r, no2) for c, r in pairs))
print("v1 target == majority of A1..A5:", sum(c["target"] == maj(r, no6) for c, r in pairs))
d = [(c, r) for c, r in pairs if c["target"] != maj(r, no6)]
print("disagree:", len(d), "== low_agreement:", sum(c["low_agreement"] for c, r in d), "split", C.Counter(c["split"] for c, r in d))
print("  of these, A2 vs A6 vote:", C.Counter((r[A[1]] == c["target"], r[A[5]] == c["target"]) for c, r in d))
odd = [(c, r) for c, r in pairs if sum(r[i] == c["target"] for i in no6) != c["agreement_count"]]
for c, r in odd: print("unreproduced:", c["concept_id"], c["agreement_count"], [r[i][7:] for i in A], r[8])
