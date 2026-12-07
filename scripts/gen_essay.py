#!/usr/bin/env python3
"""Generate a long essay on tardigrades via the local llama-server tunnel.

Resumable: sections already in OUT are skipped. Outline is cached in OUT.outline.json.
"""
import json, os, re, sys, time, urllib.request

URL = os.environ.get("URL", "http://127.0.0.1:8090/v1/chat/completions")
OUT = os.environ.get("OUT", "data/tardigrade-essay.txt")
TARGET_WORDS = int(os.environ.get("TARGET_WORDS", "170000"))
SECTION_WORDS = int(os.environ.get("SECTION_WORDS", "1500"))
SECTIONS = -(-TARGET_WORDS // SECTION_WORDS)
OUTLINE_TOKENS = 8000
SECTION_TOKENS = SECTION_WORDS * 2


def chat(prompt, max_tokens):
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    return r["choices"][0]["message"].get("content") or ""


def words(s):
    return len(s.split())


os.makedirs(os.path.dirname(OUT), exist_ok=True)
outline_path = OUT + ".outline.json"
if os.path.exists(outline_path):
    titles = json.load(open(outline_path))
else:
    titles = []
    for _ in range(SECTIONS):
        if len(titles) >= SECTIONS:
            break
        have = "\n".join(titles) if titles else "(none yet)"
        text = chat(
            f"We are planning a book-length essay on tardigrades (water bears). Titles so far:\n{have}\n\n"
            f"List {min(30, SECTIONS - len(titles))} NEW distinct section titles that continue the outline "
            "and do not repeat the titles so far. Cover biology, anatomy, cryptobiosis, extreme tolerance, "
            "genetics, ecology, taxonomy, history of research, space and astrobiology, applications, culture. "
            "One title per line, numbered, no commentary.",
            max_tokens=OUTLINE_TOKENS,
        )
        new = [re.sub(r"^\s*\d+[.)]\s*", "", ln).strip(" *#") for ln in text.splitlines() if re.match(r"^\s*\d+[.)]", ln)]
        titles += [t for t in new if t and t not in titles]
        print(f"outline batch: parsed={len(new)} total={len(titles)}", flush=True)
        json.dump(titles, open(outline_path + ".partial", "w"))
    titles = titles[:SECTIONS]
    if len(titles) < SECTIONS // 2:
        sys.exit(f"outline too short: {len(titles)} titles")
    json.dump(titles, open(outline_path, "w"))

done = 0
total = 0
if os.path.exists(OUT):
    body = open(OUT).read()
    done = body.count("\n## ")
    total = words(body)

for i in range(done, len(titles)):
    if total >= TARGET_WORDS:
        break
    prev = titles[i - 1] if i else "(start)"
    sec = ""
    for attempt in range(5):
        try:
            sec = chat(
                f"You are writing part {i + 1} of {len(titles)} of a long essay on tardigrades. "
                f"Previous section: {prev}. Write the section titled \"{titles[i]}\" in about "
                f"{SECTION_WORDS} words of continuous prose. No heading, no lists, no conclusion "
                "for the whole essay, no meta commentary.",
                max_tokens=SECTION_TOKENS,
            ).strip()
        except Exception as e:
            print(f"section {i + 1} attempt {attempt + 1} failed: {e}", flush=True)
        if words(sec) >= SECTION_WORDS // 3:
            break
        print(f"section {i + 1} attempt {attempt + 1} too short ({words(sec)} words), retrying", flush=True)
        time.sleep(10)
    else:
        sys.exit(f"section {i + 1} failed after 5 attempts")
    with open(OUT, "a") as f:
        f.write(f"\n## {titles[i]}\n\n{sec}\n")
    total += words(sec)
    print(f"section {i + 1}/{len(titles)} words_total={total}", flush=True)

print(f"DONE words={total} file={OUT}", flush=True)
