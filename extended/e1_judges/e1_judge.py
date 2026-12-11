"""E1 (LLM part): blinded correctness judgement.
 (a) pair format on the 97 sheet items, judges J1-J3, sheet X/Y order unchanged (key not read here);
 (b) single-answer format on all distinct (question, answer) of run-B answers entering T1/T2 plus E1b answers, J1 and J2."""
import csv, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import run_cached, load_cache, sel_del
JUDGES = {"J1": "gpt-4.1-2025-04-14", "J2": "gemini-3.5-flash", "J3": "deepseek-v4-pro"}
RUBRIC = ("Grade each candidate independently. A candidate is CORRECT if it gives the same answer as a reference (same entity, date, number, or yes/no; "
          "aliases, fuller or shorter names, and extra correct detail are acceptable). It is INCORRECT if it names a different answer, is a refusal or says "
          "the answer is unknown, negates the reference, hedges between alternatives, or lists several different candidates.")


def pair_prompt(q, refs, x, y):
    return (f"You are grading answers to a question against the reference answer(s).\nQuestion: {q}\nReference answer(s): {refs}\n"
            f"Candidate answer X: {x}\nCandidate answer Y: {y}\n{RUBRIC}\nReply with JSON only: {{\"X\": 1 or 0, \"Y\": 1 or 0}}")


def single_prompt(q, refs, a):
    return (f"You are grading answers to a question against the reference answer(s).\nQuestion: {q}\nReference answer(s): {refs}\n"
            f"Candidate answer: {a}\n{RUBRIC.replace('each candidate independently', 'the candidate')}\nReply with JSON only: {{\"correct\": 1 or 0}}")


def parse(txt, keys):
    m = re.search(r"\{.*?\}", txt, re.S)
    try:
        d = json.loads(m.group(0)); return [int(d[k]) for k in keys]
    except Exception:
        return None


def main():
    which = sys.argv[1]
    if which == "pairs":
        rows = list(csv.DictReader(open(HERE.parent / "stored/harm97_blinded_sheet.csv")))
        text = {int(r["item"]): pair_prompt(r["question"], r["reference_answers"], r["answer_X"], r["answer_Y"]) for r in rows}
        for j, model in JUDGES.items():
            try:
                run_cached("E1", [[j, "pair", i] for i in sorted(text)], HERE / f"pairs_{j}.jsonl", lambda k: text[k[2]], lambda k, model=model: model, max_tokens=30, workers=6)
            except Exception as e:
                print("JUDGE FAILED", j, str(e)[:300])
    if which == "single":
        from harm97 import load
        pools, qs, bge, cacheB, info = load()
        items = {}
        def add(q, a): items[json.dumps([q, a], ensure_ascii=False)] = (q, a)
        for (reader, q), v in info.items():
            m = v["m"]; add(q, cacheB[(reader, "B", q, tuple(range(m)))])
            for k in ("HARM", "CONT", "RANDM"):
                for i in v["R"][k]: add(q, cacheB[(reader, "B", q, tuple(sel_del(m, i)))])
        for r in map(json.loads, open(HERE.parent / "e1b_matched/e1b_answers.jsonl")): add(r["k"][2], r["answer"])
        judges = ("J1", "J2")
        if sys.argv[2:] and sys.argv[2].startswith("--judges="): judges = tuple(sys.argv[2].split("=")[1].split(",")); sys.argv.pop(2)
        for extra in sys.argv[2:]:
            for r in map(json.loads, open(extra)): add(r["q"], r["a"])
        print("distinct (question, answer)", len(items))
        mk = lambda k: single_prompt(pools[items[k[2]][0]]["question"], " | ".join(pools[items[k[2]][0]]["golds"]), items[k[2]][1])
        if judges != ("J1", "J2"):   # after A5: only the items of the extra files, judges as listed
            items = {}
            for extra in sys.argv[2:]:
                for r in map(json.loads, open(extra)): add(r["q"], r["a"])
            print("extra items", len(items))
        for j in judges:
            run_cached("E1", [[j, "single", key] for key in sorted(items)], HERE / f"single_{j}.jsonl", mk, lambda k, j=j: JUDGES[j], max_tokens=20, workers=8)


if __name__ == "__main__":
    main()
