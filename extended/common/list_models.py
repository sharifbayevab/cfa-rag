"""List available API models (no generation). Keys are read in code and never printed."""
import json, os, urllib.request
def key_for(name):
    for line in open(os.environ.get("CFA_ENV_FILE", ".env")):
        if line.startswith(name + "="): return line.split("=", 1)[1].strip().strip('"').strip("'")
def get(url, headers):
    try:
        return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30))
    except Exception as e:
        return {"error": f"{type(e).__name__} {str(e)[:100]}"}
o = get("https://api.openai.com/v1/models", {"Authorization": "Bearer " + key_for("OPENAI_API_KEY")})
print("OPENAI", sorted(m["id"] for m in o.get("data", []) if any(s in m["id"] for s in ("gpt-4", "gpt-5", "o3", "o4", "gpt-6"))) or o)
g = get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200", {"x-goog-api-key": key_for("GOOGLE_API_KEY")})
print("GEMINI", sorted(m["name"].split("/")[-1] for m in g.get("models", []) if "generateContent" in m.get("supportedGenerationMethods", [])) or g)
d = get("https://api.deepseek.com/models", {"Authorization": "Bearer " + key_for("DEEPSEEK_API_KEY")})
print("DEEPSEEK", [m["id"] for m in d.get("data", [])] or d)
