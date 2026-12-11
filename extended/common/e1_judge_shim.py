import json, re
def parse(txt, keys):
    m = re.search(r"\{.*?\}", txt, re.S)
    try:
        d = json.loads(m.group(0)); return [int(d[k]) for k in keys]
    except Exception:
        return None
