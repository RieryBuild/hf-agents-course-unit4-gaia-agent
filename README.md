# HF Agents Course Unit 4 — GAIA Final Assignment Agent

Final assignment agent for Unit 4 of the Hugging Face Agents Course
(Certificate of Completion). It fetches the 20 GAIA level-1 questions from
the official scoring API, answers each with a ReAct
(Thought-Action-Observation) agent, and submits answers for exact-match
scoring. Pass bar: >=30% (6/20).

## How it works

- **Model**: any OpenAI-compatible chat endpoint, configured by env vars.
  The submitted run used a free OpenAI-compatible gateway with
  `gpt-6.3-astra`.
- **Tools**: web search (Bing HTML), page visit (HTML to text), and a local
  Python executor for math, counting, and attached-file analysis.
- **Attachments**: `.py` source and `.xlsx` contents are inlined into the
  prompt; `.mp3` is transcribed locally with faster-whisper when available;
  `.png` has no vision tool wired (best-effort).
- **Loop**: one JSON action per step, observation fed back, max 10 actions
  per question, answers checkpointed to `answers.json` after each question
  (resumable). Final answers are short exact strings for exact-match scoring.
- **Honesty**: answers come only from the agent run, no manual editing.
  Submission happens only with explicit `--submit --code-link`.

## Run

```bash
pip install openpyxl          # only needed for .xlsx attachments
export LLM_BASE_URL="https://your-openai-compatible-gateway/v1"
export LLM_API_KEY="..."      # env only, never commit a key
export LLM_MODEL="gpt-6.3-astra"

python agent_gaia.py --list
python agent_gaia.py --run                     # resumable
python agent_gaia.py --submit --username <hf-username> \
    --code-link <public URL of this repo>
```

Optional: `WHISPER_PYTHON` pointing at a Python with `faster-whisper`
installed enables local mp3 transcription.
