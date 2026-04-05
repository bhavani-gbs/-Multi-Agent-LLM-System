# 🤖 Multi-Agent LLM System

> Production-style multi-agent orchestration with Google Gemini — Planner → Executor → Verifier pipeline with shared memory, retry logic, and evaluation metrics.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/AI-Gemini%202.0%20Flash-4285F4?style=flat-square&logo=google&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-4ade80?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-7c6aff?style=flat-square)

---

## 📌 Overview

A production-style multi-agent system where three specialized AI agents collaborate to complete complex tasks — each with a strict role, structured communication, and shared memory.

The Verifier's `suggested_fix` is injected back into the Executor's prompt on retry — targeted correction, not blind retry. Every agent event is logged in a structured audit trail with full evaluation metrics.

---

## 🏗️ Architecture

```
Orchestrator
    │
    ├── 🧠 Planner Agent     →  Decomposes task into ordered JSON steps
    ├── ⚙️  Executor Agent    →  Executes each step against source data
    └── ✅ Verifier Agent    →  Validates each result (PASS / FAIL + retry)
```

Each agent has a strict system prompt, communicates only via structured JSON, and writes to a shared memory object — preventing hallucination drift across steps.

---

## ✨ Features

- **Role-separated agents** with strict prompt templates
- **Shared memory** preventing hallucination drift across steps
- **Automatic retry** (up to 3×) with Verifier feedback injection
- **Rate limit handling** with dynamic wait parsed from API error
- **Structured audit log** of every agent event
- **Evaluation metrics** — accuracy, consistency std dev, hallucination rate, token usage

---

## 📁 Project Structure

```
MulitAgentSystem/
│
├── multi_agent_system.py   # Core system — all agents & orchestrator
├── requirements.txt        # Python dependencies
├── .env.example            # Safe template — copy to .env
├── .env                    # Your API key — never committed
└── README.md               # This file
```

---

## ⚙️ Setup

### 1. Clone the repo
```bash
git clone https://github.com/your-username/MulitAgentSystem.git
cd MulitAgentSystem
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
.venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your API key
```bash
cp .env.example .env
# Open .env and replace with your actual Gemini API key
```
Get your free key at: [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)

### 5. Run
```bash
python multi_agent_system.py
```

---

## 🧪 Example Task

The default example analyzes a patient report and produces a structured medical diagnosis:

```
Task: Analyze the patient report and provide a complete structured medical
      diagnosis including: primary diagnosis with ICD-10 code, severity
      assessment, identified complications, urgency level, and recommended
      immediate interventions.
```

---

## 📊 Output

Each run produces:
- Live console report with per-step **PASS/FAIL** and confidence scores
- JSON audit file saved to `/tmp/run_<run_id>.json` with full event log and metrics

---

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| `accuracy` | % of steps that passed verification |
| `avg_verify_score` | Mean verifier confidence score |
| `consistency_std_dev` | Lower = more predictable system |
| `hallucination_rate` | % of failures due to unsupported claims |
| `total_tokens` | Full token usage across all agents |

---

## 🔧 Model

Uses `gemini-2.0-flash` by default — **1,500 free requests/day**.

To swap models, change `BaseAgent.MODEL` in `multi_agent_system.py`.

---

## 🔒 Security Notes

- `.env` is gitignored — your API key is never committed
- `.env.example` is the safe placeholder committed in its place
- Run output files (`run_*.json`) are also gitignored

---

## 🤝 Contributing

Pull requests are welcome! Some ideas to extend this:
- Add more agent roles (Researcher, Summarizer, Critic)
- Build a web UI to visualize agent interactions live
- Add support for OpenAI / Claude models
- Export audit logs to a database

---

## 📄 License

MIT License — free to use and modify.

---

## 👨‍💻 Author

**G Bhavani Shanth**
B.Tech AIML | Woxsen University

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github)](https://github.com/bhavani-gbs)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat-square&logo=linkedin)](https://linkedin.com/in/bhavani-shanth-gottipalli)

> ⭐ Star this repo if you found it useful!
