#!/usr/bin/env python3
"""HF Agents Course Unit 4 final assignment agent.

Fetches the 20 GAIA level-1 questions from the official scoring API,
answers each with a ReAct agent (Thought-Action-Observation loop) backed by
an OpenAI-compatible chat model, and can submit answers for exact-match
scoring. Pass bar: >=30% (6/20).

Tools available to the agent:
  - search(query): Bing HTML search, returns titles/snippets/URLs
  - visit(url): fetch a page and return its text
  - python(code): run Python locally (for attached .py/.xlsx analysis, math)

Attachments: .py source and .xlsx contents are inlined into the prompt;
.mp3 files are transcribed locally with faster-whisper when available;
.png files are noted (no vision wired, best-effort answer).

Configuration (environment):
  LLM_BASE_URL   OpenAI-compatible base URL (default https://bansos.gratis/v1)
  LLM_API_KEY    API key for that gateway (never hardcode it)
  LLM_MODEL      model id (default gpt-6.3-astra)

Honesty rules baked in:
  - Answers come only from the agent run; no manual answer editing.
  - Submit happens only with explicit --submit plus --code-link.
  - Exact-match formatting: short final answer string only.
  - LLM calls are sequential with a minimum gap (gateway rate limits).
"""
import argparse
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

API = "https://agents-course-unit4-scoring.hf.space"
BASE_URL = os.environ.get("LLM_BASE_URL", "https://bansos.gratis/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-6.3-astra")
USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
MIN_CALL_GAP_S = 3.5
_last_call = [0.0]

# Pluggable transport: local runners may replace this to inject credentials
# through a connector surrogate instead of a raw env key.
TRANSPORT = None


def _throttle():
    wait = MIN_CALL_GAP_S - (time.time() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.time()


def llm(messages, max_tokens=3000):
    """One chat completion. Sequential, throttled, small 429 backoff."""
    payload = {"model": MODEL, "messages": messages, "max_tokens": max_tokens}
    for attempt in range(7):
        _throttle()
        try:
            if TRANSPORT is not None:
                result = TRANSPORT(payload)
            else:
                key = os.environ.get("LLM_API_KEY")
                if not key:
                    sys.exit("LLM_API_KEY not set (and no local transport injected).")
                req = urllib.request.Request(
                    BASE_URL + "/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json",
                             "User-Agent": USER_AGENT,
                             "Authorization": f"Bearer {key}"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    result = json.load(r)
            return result["choices"][0]["message"]["content"] or ""
        except Exception as e:  # noqa: BLE001 - surface after retries
            msg = str(e)
            transient = any(c in msg for c in
                            ("429", "LX-429", "500", "502", "503", "504",
                             "524", "timed out", "Timeout", "reset"))
            if transient and attempt < 6:
                print(f"  gateway busy ({msg[:60]}), waiting 40s "
                      f"(attempt {attempt + 1})", flush=True)
                time.sleep(40)
                continue
            raise
    raise RuntimeError("llm retries exhausted")


# ---------------- tools ----------------

def _clean(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def tool_search(query):
    """Bing HTML search (DuckDuckGo bot-challenges this egress IP)."""
    import base64
    url = "https://www.bing.com/search?q=" + urllib.parse.quote_plus(query)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        page = r.read().decode("utf-8", errors="replace")
    results = []
    for block in re.split(r'<li class="b_algo"', page)[1:]:
        m = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                      block, re.S)
        if not m:
            continue
        href = html.unescape(m.group(1))
        if "bing.com/ck/a" in href:
            u = urllib.parse.parse_qs(
                urllib.parse.urlparse(href).query).get("u", [""])[0]
            if u.startswith("a1"):
                try:
                    href = base64.urlsafe_b64decode(u[2:] + "==").decode()
                except Exception:  # noqa: BLE001
                    pass
        sn = re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
        results.append(f"- {_clean(m.group(2))}\n  {href}\n"
                       f"  {_clean(sn.group(1) if sn else '')}")
        if len(results) >= 8:
            break
    return "\n".join(results) if results else "No search results."


def tool_visit(url):
    text = ""
    for attempt in range(3):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read(2_000_000).decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                raise
            time.sleep(6)
            continue
        raw = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
        text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n", text).strip()
        # Wikimedia intermittently serves a short robot-policy block page.
        if len(text) > 600 or "robot policy" not in text:
            break
        time.sleep(6)
    return text[:9000] if text else "(empty page)"


def tool_python(code):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True,
                           text=True, timeout=120)
        out = (p.stdout or "") + (("\nSTDERR: " + p.stderr) if p.stderr else "")
        return out.strip()[:6000] or "(no output)"
    except subprocess.TimeoutExpired:
        return "Python timed out after 120s."
    finally:
        os.unlink(path)


TOOLS = {"search": tool_search, "visit": tool_visit, "python": tool_python}

SYSTEM = """You are a research agent answering one GAIA benchmark question.
Work in a Thought-Action-Observation loop. Reply with ONE JSON object only,
no markdown fences, in one of these two shapes:
  {"thought": "...", "action": "search"|"visit"|"python", "action_input": "..."}
  {"thought": "...", "final_answer": "..."}

Tools:
- search: web search, input is the query string. Use it to verify facts;
  do not rely on memory alone for specific names, dates, or numbers.
- visit: input is a URL, returns page text. Prefer Wikipedia and primary
  sources. For Wikipedia history questions, the page text plus search
  snippets usually suffice; try the article and its talk/history mentions.
- python: input is Python code; print() what you need. Use for math,
  counting, table logic, and analysing attached file contents.

Rules:
- One action per reply. After each action you get an Observation.
- You have at most 10 actions. Be efficient: search with precise queries,
  visit only promising pages.
- final_answer must be the SHORT exact answer only: a name, number, or
  short phrase. No units unless the question asks, no "FINAL ANSWER"
  prefix, no trailing period or explanation. Match the format the
  question requests exactly (e.g. only first name, only city name,
  comma-separated pair).
- Numbers: digits only unless the question implies words.
- If evidence conflicts, prefer the source the question points to."""


def extract_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def answer_question(question, attachment_note="", max_steps=10):
    user = f"Question: {question}"
    if attachment_note:
        user += f"\n\n{attachment_note}"
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
    for step in range(max_steps + 1):
        reply = llm(messages)
        messages.append({"role": "assistant", "content": reply})
        obj = extract_json(reply)
        if obj is None:
            messages.append({"role": "user", "content":
                             "Observation: reply was not valid JSON. Reply with "
                             "one JSON object only, per the system instructions."})
            continue
        if "final_answer" in obj:
            return str(obj["final_answer"]).strip()
        action, inp = obj.get("action"), str(obj.get("action_input", ""))
        if step == max_steps or action not in TOOLS:
            messages.append({"role": "user", "content":
                             "Observation: no more actions allowed. Give your "
                             "best final_answer now as one JSON object."})
            continue
        try:
            obs = TOOLS[action](inp)
        except Exception as e:  # noqa: BLE001
            obs = f"Tool error: {e}"
        print(f"    step {step + 1}: {action}({inp[:80]!r}) -> {len(obs)} chars",
              flush=True)
        messages.append({"role": "user",
                         "content": f"Observation:\n{obs[:9000]}"})
    return ""


# ---------------- attachments ----------------

def fetch_questions():
    req = urllib.request.Request(f"{API}/questions",
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def download_file(task_id, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, task_id)
    req = urllib.request.Request(f"{API}/files/{task_id}",
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def attachment_note(q, dest_dir):
    name = q.get("file_name")
    if not name:
        return ""
    path = None
    for attempt in range(3):
        try:
            path = download_file(q["task_id"], dest_dir)
            break
        except Exception:  # noqa: BLE001 - upstream file store may 404
            time.sleep(4)
    if path is None:
        return (f"Attached file {name} could not be downloaded from the "
                "scoring API (404). Answer best-effort from the question text.")
    ext = os.path.splitext(name)[1].lower()
    if ext == ".py":
        src = open(path, encoding="utf-8", errors="replace").read()
        return (f"Attached Python file {name} (saved at {path}), source:\n"
                f"```python\n{src[:8000]}\n```\n"
                "You may run it via the python tool by reading that path.")
    if ext == ".xlsx":
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, data_only=True)
            lines = []
            for ws in wb.worksheets:
                lines.append(f"Sheet: {ws.title} ({ws.max_row}x{ws.max_column})")
                for row in ws.iter_rows(values_only=True):
                    lines.append("\t".join("" if c is None else str(c) for c in row))
                    if len(lines) > 400:
                        break
            return (f"Attached Excel file {name} (saved at {path}), contents:\n"
                    + "\n".join(lines)[:12000]
                    + "\nUse the python tool with openpyxl on that path for exact sums.")
        except Exception as e:  # noqa: BLE001
            return f"Attached Excel file {name} at {path}; read it with python/openpyxl. ({e})"
    if ext == ".mp3":
        transcript = transcribe(path)
        if transcript:
            return f"Attached audio {name}, local transcript:\n{transcript[:8000]}"
        return f"Attached audio {name} at {path}; transcription unavailable."
    if ext == ".png":
        return (f"Attached image {name} at {path}; no vision tool wired. "
                "Answer best-effort from the question text.")
    return f"Attached file {name} at {path}."


def transcribe(path):
    """Local faster-whisper transcription if available; else empty string."""
    venv_py = os.environ.get("WHISPER_PYTHON", "")
    code = (
        "import sys\n"
        "from faster_whisper import WhisperModel\n"
        "m = WhisperModel('small', device='cpu', compute_type='int8')\n"
        "segs, _ = m.transcribe(sys.argv[1])\n"
        "print(' '.join(s.text.strip() for s in segs))\n")
    for py in ([venv_py] if venv_py else []) + [sys.executable]:
        try:
            p = subprocess.run([py, "-c", code, path], capture_output=True,
                               text=True, timeout=900)
            if p.returncode == 0 and p.stdout.strip():
                return p.stdout.strip()
        except Exception:  # noqa: BLE001
            continue
    return ""


# ---------------- run / submit ----------------

def run_all(questions, out_path, only=None):
    answers = []
    if os.path.exists(out_path):
        answers = json.load(open(out_path))
    done = {a["task_id"] for a in answers}
    for i, q in enumerate(questions, 1):
        if q["task_id"] in done or (only and q["task_id"] not in only):
            continue
        print(f"[{i}/{len(questions)}] {q['task_id']} {q.get('file_name') or ''}",
              flush=True)
        note = attachment_note(q, "gaia_files")
        ans = answer_question(q["question"], note)
        print(f"  -> {ans!r}", flush=True)
        answers.append({"task_id": q["task_id"], "submitted_answer": ans})
        json.dump(answers, open(out_path, "w"), indent=2)
    return answers


def submit(username, code_link, answers):
    payload = json.dumps({"username": username, "agent_code": code_link,
                          "answers": answers}).encode()
    req = urllib.request.Request(f"{API}/submit", data=payload,
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--username", default="RieryBuild")
    ap.add_argument("--code-link", default="")
    ap.add_argument("--out", default="answers.json")
    ap.add_argument("--only", default="", help="comma-separated task_ids")
    args = ap.parse_args()

    questions = fetch_questions()
    print(f"{len(questions)} questions, "
          f"{sum(1 for q in questions if q.get('file_name'))} with files")
    if args.list:
        for i, q in enumerate(questions, 1):
            print(i, q["task_id"], q.get("file_name") or "-")
    if args.run:
        only = set(args.only.split(",")) if args.only else None
        run_all(questions, args.out, only)
    if args.submit:
        if not args.code_link:
            sys.exit("--code-link required: public URL of the agent code")
        answers = json.load(open(args.out))
        print(json.dumps(submit(args.username, args.code_link, answers), indent=2))
