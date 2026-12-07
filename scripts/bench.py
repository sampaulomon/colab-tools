import json, sys, urllib.request, urllib.error
p = open("data/moby-75k.txt").read()
body = json.dumps({"prompt": p, "n_predict": 64, "temperature": 0, "cache_prompt": False}).encode()
req = urllib.request.Request("http://127.0.0.1:8090/completion", body, {"Content-Type": "application/json"})
try:
    r = json.load(urllib.request.urlopen(req, timeout=900))
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode()[:400]); sys.exit(1)
t = r["timings"]
print(json.dumps({k: t.get(k) for k in ["prompt_n","prompt_per_second","predicted_n","predicted_per_second","draft_n","draft_n_accepted"]}, indent=2))
