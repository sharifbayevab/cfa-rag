"""Shared helpers for the extended experiments: API readers/judges with a cost ledger and a spend guard,
resumable JSONL caches, hash subsets.  Keys are read from .env in code and never printed."""
import hashlib, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
REPRO = WORK.parents[1] / "experiments/repro"
sys.path.insert(0, str(REPRO))
LEDGER = WORK / "COST_LEDGER.jsonl"
CAP_USD = 33.0
_lock = threading.Lock()

# USD per million tokens: (input, cached input, output).  Project-record prices; entries marked * are assumptions.
PRICE = {
    "gpt-4o-mini-2024-07-18": (0.15, 0.075, 0.60), "gpt-4.1-2025-04-14": (2.00, 0.50, 8.00),
    "gpt-4.1-mini-2025-04-14": (0.40, 0.10, 1.60), "gpt-5-mini-2025-08-07": (0.25, 0.025, 2.00),
    "gemini-3.5-flash-lite": (0.10, 0.10, 0.40), "gemini-3.1-flash-lite": (0.25, 0.25, 1.50),
    "gemini-3.5-flash": (0.50, 0.50, 3.00),      # * assumed
    "gemini-2.5-flash": (0.30, 0.30, 2.50),
    "deepseek-v4-pro": (0.60, 0.60, 2.40),       # * assumed
}


def key_for(name):
    for line in open(os.environ.get("CFA_ENV_FILE", ".env")):
        if line.startswith(name + "="): return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("missing key " + name)


def jl(path): return [json.loads(x) for x in open(path) if x.strip()]


def spent(exp=None):
    tot = 0.0
    if LEDGER.exists():
        for r in jl(LEDGER):
            if exp is None or r["exp"] == exp: tot += r["usd"]
    return tot


_spent_cache = {"t": 0.0, "v": 0.0}


def log_usage(exp, model, pin, cached, pout, n=1):
    a, c, o = PRICE[model]; usd = ((pin - cached) * a + cached * c + pout * o) / 1e6
    with _lock:
        with open(LEDGER, "a") as f:
            f.write(json.dumps({"t": round(time.time()), "exp": exp, "model": model, "in": pin, "cached": cached, "out": pout, "usd": usd}) + "\n")
        _spent_cache["v"] += usd
    return usd


def guard():
    with _lock:
        if _spent_cache["t"] == 0.0: _spent_cache["v"] = spent(); _spent_cache["t"] = time.time()
        if _spent_cache["v"] >= CAP_USD: raise SystemExit(f"SPEND GUARD: estimated total ${_spent_cache['v']:.2f} >= ${CAP_USD}")


_clients = {}


def _openai(base=None, keyname="OPENAI_API_KEY"):
    k = (base, keyname)
    if k not in _clients:
        from openai import OpenAI
        _clients[k] = OpenAI(api_key=key_for(keyname), base_url=base, timeout=180)
    return _clients[k]


def _gemini():
    if "gem" not in _clients:
        import logging
        from google import genai
        from google.genai import types as gt
        logging.getLogger("google_genai").setLevel(logging.ERROR); logging.getLogger("google_genai.types").setLevel(logging.ERROR)
        _clients["gem"] = (genai.Client(api_key=key_for("GOOGLE_API_KEY"), http_options=gt.HttpOptions(timeout=120000)), gt)
    return _clients["gem"]


def ask(exp, model, text, max_tokens=48, json_mode=False):
    """One call.  Returns (answer, meta).  Reader calls use the paper's parameters (temperature 0, seed 0)."""
    guard()
    if model.startswith("gpt-5"):
        r = _openai().chat.completions.create(model=model, max_completion_tokens=4000, messages=[{"role": "user", "content": text}])
        u = r.usage; cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        rt = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
        log_usage(exp, model, u.prompt_tokens, cached, u.completion_tokens)
        return (r.choices[0].message.content or "").strip(), {"model": r.model, "in": u.prompt_tokens, "cached": cached, "out": u.completion_tokens, "reasoning": rt, "finish": r.choices[0].finish_reason}
    if model.startswith("gpt-"):
        kw = {"response_format": {"type": "json_object"}} if json_mode else {}
        r = _openai().chat.completions.create(model=model, temperature=0, max_tokens=max_tokens, seed=0, messages=[{"role": "user", "content": text}], **kw)
        u = r.usage; cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        log_usage(exp, model, u.prompt_tokens, cached, u.completion_tokens)
        return (r.choices[0].message.content or "").strip(), {"model": r.model, "in": u.prompt_tokens, "cached": cached, "out": u.completion_tokens}
    if model.startswith("deepseek"):
        r = _openai("https://api.deepseek.com", "DEEPSEEK_API_KEY").chat.completions.create(model=model, temperature=0, max_tokens=max(max_tokens, 4000), messages=[{"role": "user", "content": text}])
        u = r.usage; log_usage(exp, model, u.prompt_tokens, 0, u.completion_tokens)
        return (r.choices[0].message.content or "").strip(), {"model": r.model, "in": u.prompt_tokens, "cached": 0, "out": u.completion_tokens}
    if model.startswith("gemini"):
        client, gt = _gemini()
        if model == "gemini-3.5-flash-lite": cfg = gt.GenerateContentConfig(temperature=0.0, max_output_tokens=max_tokens)  # paper's reader call
        elif model == "gemini-2.5-flash": cfg = gt.GenerateContentConfig(temperature=0.0, max_output_tokens=4000, thinking_config=gt.ThinkingConfig(thinking_budget=512))  # reasoning reader E3a2
        else: cfg = gt.GenerateContentConfig(temperature=0.0, max_output_tokens=max(max_tokens, 1000))
        r = client.models.generate_content(model=model, contents=text, config=cfg)
        um = r.usage_metadata; pin = um.prompt_token_count or 0; th = getattr(um, "thoughts_token_count", 0) or 0; pout = (um.candidates_token_count or 0) + th
        log_usage(exp, model, pin, 0, pout)
        fin = str(r.candidates[0].finish_reason).split(".")[-1].lower() if r.candidates else "none"
        return (r.text or "").strip(), {"model": model, "in": pin, "cached": 0, "out": pout, "reasoning": th, "finish": fin}
    raise ValueError(model)


def run_cached(exp, jobs, cache_path, make_text, model_of, max_tokens=48, workers=10, json_mode=False, every=500):
    """jobs: hashable keys (JSON-serialisable tuples).  Cache rows: {"k": key, "answer":..., "meta":...}.  Returns dict key->answer."""
    cache_path = Path(cache_path); cache = {}
    if cache_path.exists():
        for r in jl(cache_path): cache[_h(r["k"])] = r
    todo = [k for k in jobs if _h(k) not in cache]
    todo = list(dict((_h(k), k) for k in todo).values())
    print(f"[{exp}] jobs {len(jobs)} cached {len(jobs) - len(todo)} todo {len(todo)} spent_total ${spent():.2f}", flush=True)

    def call(k):
        err = None
        for attempt in range(8):
            try:
                ans, meta = ask(exp, model_of(k), make_text(k), max_tokens=max_tokens, json_mode=json_mode); return k, ans, meta
            except SystemExit: raise
            except Exception as e:
                err = e
                if any(s in str(e) for s in ("401", "API key", "insufficient_quota", "invalid_api_key")): break
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"failed {k}: {type(err).__name__} {str(err)[:300]}")
    t0 = time.time()
    if todo:
        with open(cache_path, "a") as stream, ThreadPoolExecutor(workers) as ex:
            for n, (k, ans, meta) in enumerate(ex.map(call, todo), 1):
                row = {"k": _j(k), "answer": ans, "meta": meta, "t": round(time.time())}
                cache[_h(k)] = row; stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                if n % every == 0: stream.flush(); print(f"  {n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    return Cache(cache)


def _j(k): return json.loads(json.dumps(k))
def _h(k): return json.dumps(_j(k), ensure_ascii=False, sort_keys=True)


class Cache:
    def __init__(self, d): self.d = d
    def __getitem__(self, k): return self.d[_h(k)]["answer"]
    def meta(self, k): return self.d[_h(k)]["meta"]
    def row(self, k): return self.d[_h(k)]
    def __contains__(self, k): return _h(k) in self.d


def load_cache(path):
    d = {}
    if Path(path).exists():
        for r in jl(path): d[_h(r["k"])] = r
    return Cache(d)


def s150(pools, n_per=50):
    by = {}
    for q, p in pools.items(): by.setdefault(p["dataset"], []).append(q)
    for d in by: by[d] = sorted(by[d], key=lambda q: hashlib.sha256((bytes.fromhex("7265737562323032367c").decode() + q).encode()).hexdigest())[:n_per]
    return [by[d][r] for r in range(n_per) for d in sorted(by)]


def sel_del(m, i): return [j for j in range(m) if j != i]
