"""Human rating: agreement of two blinded raters with each other, with the LLM judges and with cover-EM; confirmed corrections."""
import json, csv, sys
from openpyxl import load_workbook
key = {k["item"]: k for k in json.load(open("stored/harm97_blinded_key.json"))}
sheet = {int(r["item"]): r for r in csv.DictReader(open("stored/harm97_blinded_sheet.csv", encoding="utf-8"))}
def load(f):
    rows = list(load_workbook(f, data_only=True).active.iter_rows(values_only=True))[1:]
    out = {}
    for r in rows:
        it = int(r[0]); s = sheet[it]
        assert (r[1], r[3], r[4]) == (s["question"], s["answer_X"], s["answer_Y"]), f"row {it} text changed"
        x, y = int(r[5]), int(r[6]); k = key[it]
        b, a = (y, x) if k["X_is"] == "after" else (x, y)
        out[it] = {"before": b, "after": a, "note": r[7]}
    return out
A = load("human_rating/filled/rater_A.xlsx"); B = load("human_rating/filled/rater_B.xlsx")
llm = {}
for r in csv.DictReader(open("e1_judges/e1_llm_labels.csv", encoding="utf-8")): llm.setdefault(int(r["item"]), {})[r.get("side")] = r
def kappa(p, q):
    n = len(p); po = sum(a == b for a, b in zip(p, q)) / n
    pa = sum(p) / n; pb = sum(q) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0
items = sorted(key)
vec = lambda d: [d[i][s] for i in items for s in ("before", "after")]
cov = [int(key[i]["coverEM_" + s]) for i in items for s in ("before", "after")]
res = {"n_pairs": len(items)}
res["A~B"] = kappa(vec(A), vec(B)); res["A~coverEM"] = kappa(vec(A), cov); res["B~coverEM"] = kappa(vec(B), cov)
cols = [c for c in next(iter(csv.DictReader(open("e1_judges/e1_llm_labels.csv", encoding="utf-8")))).keys()]
res["llm_label_columns"] = cols
for name, d in (("A", A), ("B", B)):
    fixed = sum(d[i]["before"] == 0 and d[i]["after"] == 1 for i in items)
    broke = sum(d[i]["before"] == 1 and d[i]["after"] == 0 for i in items)
    cov_fixed = [i for i in items if key[i]["coverEM_before"] == 0 and key[i]["coverEM_after"] == 1]
    conf = sum(d[i]["before"] == 0 and d[i]["after"] == 1 for i in cov_fixed)
    res[name] = {"fixed": fixed, "broke": broke, "before_correct": sum(d[i]["before"] for i in items), "after_correct": sum(d[i]["after"] for i in items), "coverEM_corrections_confirmed": f"{conf}/{len(cov_fixed)}"}
both = {i: {s: int(A[i][s] and B[i][s]) for s in ("before", "after")} for i in items}
agree = [i for i in items if A[i] ["before"] == B[i]["before"] and A[i]["after"] == B[i]["after"]]
res["both_agree_items"] = len(agree)
res["consensus_fixed_broke(agreed items)"] = (sum(A[i]["before"] == 0 and A[i]["after"] == 1 for i in agree), sum(A[i]["before"] == 1 and A[i]["after"] == 0 for i in agree))
json.dump(res, open("human_rating/human_results.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
