"""
Multi-Agent LLM System
Architecture: Planner → Executor → Verifier
Uses: Gemini-2.5-flash 
Task Example: "Analyze a patient report and provide structured diagnosis"
"""

import json
import time
import uuid
import logging
import re
from dataclasses import dataclass, field, asdict
from typing import Optional
from datetime import datetime, timezone

from dotenv import load_dotenv
import os

load_dotenv() 

from google import genai
from google.genai import types
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ─────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("multi_agent")


# ─────────────────────────────────────────────
# SHARED MEMORY
# ─────────────────────────────────────────────

@dataclass
class AgentMemory:
    """Shared memory passed between all agents throughout the pipeline."""
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    task: str = ""
    plan: list[dict] = field(default_factory=list)           # Planner output
    step_results: list[dict] = field(default_factory=list)   # Executor outputs
    verify_results: list[dict] = field(default_factory=list) # Verifier outputs
    retry_counts: dict = field(default_factory=dict)         # step_id → int
    final_output: Optional[dict] = None
    audit_log: list[dict] = field(default_factory=list)      # Full structured log
    token_usage: dict = field(default_factory=lambda: {
        "planner": 0, "executor": 0, "verifier": 0
    })
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def log_event(self, agent: str, event_type: str, data: dict):
        self.audit_log.append({
            "ts": datetime.now(timezone.utc).isoformat(),
            "agent": agent,
            "event": event_type,
            "data": data
        })

    def get_context_summary(self) -> str:
        """Compact context string injected into every agent call to prevent hallucination drift."""
        completed = [r for r in self.step_results if r.get("status") == "done"]
        lines = [f"Task: {self.task}"]
        if self.plan:
            lines.append(f"Total plan steps: {len(self.plan)}")
        if completed:
            lines.append("Completed steps:")
            for r in completed:
                lines.append(f"  [{r['step_id']}] {r['step_title']}: {r['summary']}")
        return "\n".join(lines)


# ─────────────────────────────────────────────
# PROMPT TEMPLATES
# ─────────────────────────────────────────────

PLANNER_SYSTEM_PROMPT = """You are a Planner Agent in a multi-agent reasoning system.

YOUR ROLE:
- Receive a complex task.
- Decompose it into a precise, ordered list of atomic steps.
- Each step must be independently executable by an Executor Agent.

STRICT RULES:
1. Output ONLY valid JSON. No prose before or after.
2. Each step must have: step_id (e.g. "S1"), title, instruction, expected_output_type, depends_on (list of step_ids).
3. Steps must be minimal: one action per step, no compound instructions.
4. Avoid vague verbs like "analyze" without specifying what to look for.
5. The plan must be complete: a reader with no prior context must be able to execute it.
6. Max 8 steps. If the task requires more, abstract sub-tasks into single steps.
7. Do NOT generate the answers—only the plan.

OUTPUT FORMAT (strict):
{
  "plan_id": "<uuid>",
  "task_summary": "<one sentence>",
  "steps": [
    {
      "step_id": "S1",
      "title": "<short title>",
      "instruction": "<precise instruction>",
      "expected_output_type": "string | list | dict | number",
      "depends_on": []
    }
  ]
}"""

EXECUTOR_SYSTEM_PROMPT = """You are an Executor Agent in a multi-agent reasoning system.

YOUR ROLE:
- Receive one specific step from a plan.
- Execute ONLY that step using the provided context.
- Return a precise, factual result.

STRICT RULES:
1. Output ONLY valid JSON. No prose before or after.
2. Do NOT perform steps other than the one assigned.
3. Do NOT infer or fabricate information not in the provided context.
4. If information is missing, set "status": "incomplete" and explain in "error".
5. Be specific: no vague statements like "the patient may have...".
6. Every claim must be traceable to the input context.
7. Confidence score: 0.0–1.0. Use 1.0 only if the fact is explicitly stated.

OUTPUT FORMAT (strict):
{
  "step_id": "<step_id>",
  "step_title": "<title>",
  "status": "done | incomplete | error",
  "result": <output matching expected_output_type>,
  "summary": "<one sentence summary of what was found>",
  "confidence": <0.0–1.0>,
  "sources_used": ["<quoted phrase from input>"],
  "error": null
}"""

VERIFIER_SYSTEM_PROMPT = """You are a Verifier Agent in a multi-agent reasoning system.

YOUR ROLE:
- Receive a single Executor result and the original step instruction.
- Determine if the result is accurate, consistent, and complete.
- Reject hallucinations, vague claims, and unsupported statements.

STRICT RULES:
1. Output ONLY valid JSON. No prose before or after.
2. Check: (a) does the result directly address the instruction?, (b) are all claims traceable to the source context?, (c) is the output type correct?, (d) is confidence calibrated?
3. If you find ANY unsupported claim, mark verdict: "FAIL".
4. Do NOT add new information—only validate what the Executor returned.
5. Provide a specific failure reason if FAIL (quote the offending text).
6. Be strict: a vague result with no citations is a FAIL.

OUTPUT FORMAT (strict):
{
  "step_id": "<step_id>",
  "verdict": "PASS | FAIL",
  "score": <0.0–1.0>,
  "checks": {
    "addresses_instruction": true | false,
    "claims_are_supported": true | false,
    "output_type_correct": true | false,
    "confidence_calibrated": true | false
  },
  "failure_reason": null | "<exact reason with quoted offending text>",
  "suggested_fix": null | "<what the executor should do differently>"
}"""


# ─────────────────────────────────────────────
# AGENT BASE
# ─────────────────────────────────────────────

class BaseAgent:
    MODEL = "gemini-2.5-flash"
    MAX_TOKENS = 1500

    def __init__(self, memory: AgentMemory):  # no client param needed
        self.memory = memory

    def _call(self, system: str, user: str, agent_name: str) -> dict:
        """Call the Gemini API and parse JSON response. Raises on parse failure."""
        start = time.time()
        response = client.models.generate_content(
            model=self.MODEL,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=self.MAX_TOKENS,
                temperature=0.2,
                response_mime_type="application/json"
            )
        )
        elapsed = round(time.time() - start, 2)
        raw = response.text.strip()
        tokens = response.usage_metadata.total_token_count
        self.memory.token_usage[agent_name] += tokens
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"[{agent_name}] JSON parse error: {e}\nRaw:\n{raw}")
        log.info(f"[{agent_name}] ✓ {tokens} tokens in {elapsed}s")
        return parsed

# ─────────────────────────────────────────────
# PLANNER AGENT
# ─────────────────────────────────────────────

class PlannerAgent(BaseAgent):
    def plan(self, task: str) -> list[dict]:
        log.info("── Planner: decomposing task...")
        user_msg = f"""Task to decompose:\n\n{task}\n\nReturn the plan as JSON now."""

        result = self._call(PLANNER_SYSTEM_PROMPT, user_msg, "planner")

        if "steps" not in result:
            raise ValueError("Planner did not return a 'steps' field.")

        steps = result["steps"]
        log.info(f"── Planner: {len(steps)} steps generated.")

        self.memory.log_event("planner", "plan_created", {
            "task_summary": result.get("task_summary", ""),
            "num_steps": len(steps),
            "steps": steps
        })
        return steps


# ─────────────────────────────────────────────
# EXECUTOR AGENT
# ─────────────────────────────────────────────

class ExecutorAgent(BaseAgent):
    def execute(self, step: dict, context: str) -> dict:
        log.info(f"── Executor: running step {step['step_id']} — {step['title']}")

        context_summary = self.memory.get_context_summary()

        user_msg = f"""Execute the following step precisely.

=== TASK CONTEXT ===
{context_summary}

=== SOURCE DATA ===
{context}

=== STEP TO EXECUTE ===
Step ID: {step['step_id']}
Title: {step['title']}
Instruction: {step['instruction']}
Expected output type: {step['expected_output_type']}

Return the result as JSON now."""

        result = self._call(EXECUTOR_SYSTEM_PROMPT, user_msg, "executor")
        result["step_id"] = step["step_id"]   # enforce
        result["step_title"] = step["title"]

        self.memory.log_event("executor", "step_executed", {
            "step_id": step["step_id"],
            "status": result.get("status"),
            "confidence": result.get("confidence"),
            "summary": result.get("summary")
        })
        return result


# ─────────────────────────────────────────────
# VERIFIER AGENT
# ─────────────────────────────────────────────

class VerifierAgent(BaseAgent):
    def verify(self, step: dict, exec_result: dict, context: str) -> dict:
        log.info(f"── Verifier: checking step {step['step_id']}...")

        user_msg = f"""Verify the following Executor result.

=== ORIGINAL INSTRUCTION ===
{step['instruction']}

=== SOURCE DATA (ground truth) ===
{context}

=== EXECUTOR RESULT ===
{json.dumps(exec_result, indent=2)}

Return your verification as JSON now."""

        result = self._call(VERIFIER_SYSTEM_PROMPT, user_msg, "verifier")
        result["step_id"] = step["step_id"]

        verdict = result.get("verdict", "FAIL")
        score = result.get("score", 0.0)
        log.info(f"── Verifier: {verdict} (score={score})")

        self.memory.log_event("verifier", "step_verified", {
            "step_id": step["step_id"],
            "verdict": verdict,
            "score": score,
            "failure_reason": result.get("failure_reason")
        })
        return result


# ─────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────

MAX_RETRIES = 3

class Orchestrator:
    def __init__(self):
        self.client = None

    def run(self, task: str, context: str) -> AgentMemory:
        memory = AgentMemory(task=task)

        log.info(f"\n{'='*60}")
        log.info(f"Run ID: {memory.run_id}")
        log.info(f"Task: {task}")
        log.info(f"{'='*60}\n")

        planner = PlannerAgent(memory)
        executor = ExecutorAgent(memory)
        verifier = VerifierAgent(memory)

        # ── PHASE 1: PLAN
        try:
            memory.plan = planner.plan(task)
        except Exception as e:
            log.error(f"Planner failed: {e}")
            memory.log_event("orchestrator", "fatal_error", {"phase": "planning", "error": str(e)})
            return memory

        # ── PHASE 2: EXECUTE + VERIFY (step by step)
        for step in memory.plan:
            sid = step["step_id"]
            memory.retry_counts[sid] = 0
            exec_result = None
            verify_result = None
            passed = False

            while memory.retry_counts[sid] < MAX_RETRIES:
                attempt = memory.retry_counts[sid] + 1
                log.info(f"\n[{sid}] Attempt {attempt}/{MAX_RETRIES}")

                # Execute
                try:
                    exec_result = executor.execute(step, context)
                except Exception as e:
                    error_str = str(e)
                    if "429" in error_str:
                        match = re.search(r'retry_delay\s*{\s*seconds:\s*(\d+)', error_str)
                        wait = int(match.group(1)) + 2 if match else 60
                        log.warning(f"[{sid}] Rate limited. Waiting {wait}s before retry...")
                        time.sleep(wait)
                    else:
                        log.error(f"Executor error on {sid}: {e}")
                    memory.retry_counts[sid] += 1
                    continue

                if exec_result.get("status") == "error":
                    log.warning(f"Executor returned error for {sid}: {exec_result.get('error')}")
                    memory.retry_counts[sid] += 1
                    continue

                # Verify
                try:
                    verify_result = verifier.verify(step, exec_result, context)
                except Exception as e:
                    error_str = str(e)
                    if "429" in error_str:
                        match = re.search(r'retry_delay\s*{\s*seconds:\s*(\d+)', error_str)
                        wait = int(match.group(1)) + 2 if match else 60
                        log.warning(f"[{sid}] Rate limited. Waiting {wait}s before retry...")
                        time.sleep(wait)
                    else:
                        log.error(f"Verifier error on {sid}: {e}")
                    memory.retry_counts[sid] += 1
                    continue

                if verify_result.get("verdict") == "PASS":
                    passed = True
                    log.info(f"[{sid}] ✅ PASSED")
                    break
                else:
                    reason = verify_result.get("failure_reason", "unknown")
                    fix = verify_result.get("suggested_fix", "")
                    log.warning(f"[{sid}] ❌ FAILED — {reason}")
                    log.info(f"[{sid}] Suggested fix: {fix}")

                    # Inject fix into step instruction for retry
                    step = dict(step)
                    step["instruction"] = (
                        f"{step['instruction']}\n\n"
                        f"PREVIOUS ATTEMPT FAILED: {reason}\n"
                        f"REQUIRED FIX: {fix}"
                    )
                    memory.retry_counts[sid] += 1

            # Record results regardless
            if exec_result:
                memory.step_results.append(exec_result)
            if verify_result:
                memory.verify_results.append(verify_result)

            if not passed:
                log.warning(f"[{sid}] ⚠ Could not pass after {MAX_RETRIES} attempts. Continuing.")
                memory.log_event("orchestrator", "step_max_retries_exceeded", {"step_id": sid})

        # ── PHASE 3: COMPILE FINAL OUTPUT
        memory.final_output = self._compile_output(memory)
        log.info("\n✅ Run complete.")
        return memory

    def _compile_output(self, memory: AgentMemory) -> dict:
        """Assemble a clean final output from all verified step results."""
        passed = [
            r for r, v in zip(memory.step_results, memory.verify_results)
            if v.get("verdict") == "PASS"
        ]
        failed = [
            r for r, v in zip(memory.step_results, memory.verify_results)
            if v.get("verdict") != "PASS"
        ]
        avg_score = (
            sum(v.get("score", 0) for v in memory.verify_results) / len(memory.verify_results)
            if memory.verify_results else 0
        )
        return {
            "run_id": memory.run_id,
            "task": memory.task,
            "total_steps": len(memory.plan),
            "passed_steps": len(passed),
            "failed_steps": len(failed),
            "avg_verify_score": round(avg_score, 3),
            "results": [
                {"step_id": r["step_id"], "title": r["step_title"], "result": r["result"], "confidence": r.get("confidence")}
                for r in passed
            ],
            "unverified_results": [
                {"step_id": r["step_id"], "title": r["step_title"], "result": r["result"]}
                for r in failed
            ],
            "token_usage": memory.token_usage,
            "retries": memory.retry_counts,
            "timestamp": memory.created_at
        }


# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────

def evaluate_run(memory: AgentMemory) -> dict:
    """
    Compute evaluation metrics for a completed run.
    Metrics:
      - accuracy:    % of steps that passed verification
      - consistency: std deviation of verify scores (lower = more consistent)
      - error_reduction: % of step failures caught and retried by verifier
      - avg_confidence: mean executor confidence on passed steps
      - hallucination_rate: % of failed steps that cite "unsupported claim"
    """
    n = len(memory.plan)
    if n == 0:
        return {"error": "no steps in plan"}

    passed = sum(1 for v in memory.verify_results if v.get("verdict") == "PASS")
    scores = [v.get("score", 0) for v in memory.verify_results]
    conf_passed = [
        r.get("confidence", 0)
        for r, v in zip(memory.step_results, memory.verify_results)
        if v.get("verdict") == "PASS"
    ]
    total_retries = sum(memory.retry_counts.values())
    failures_with_hallucination = sum(
        1 for v in memory.verify_results
        if v.get("verdict") == "FAIL"
        and v.get("failure_reason")
        and any(kw in v["failure_reason"].lower() for kw in ["unsupported", "not in", "fabricat", "not mentioned", "hallucin"])
    )
    failed_count = n - passed

    mean_score = sum(scores) / len(scores) if scores else 0
    variance = sum((s - mean_score) ** 2 for s in scores) / len(scores) if scores else 0
    std_dev = variance ** 0.5

    return {
        "accuracy": round(passed / n, 3),
        "steps_passed": passed,
        "steps_total": n,
        "avg_verify_score": round(mean_score, 3),
        "consistency_std_dev": round(std_dev, 3),
        "avg_confidence_passed": round(sum(conf_passed) / len(conf_passed), 3) if conf_passed else None,
        "total_retries": total_retries,
        "hallucination_flags": failures_with_hallucination,
        "hallucination_rate": round(failures_with_hallucination / failed_count, 3) if failed_count > 0 else 0.0,
        "total_tokens": sum(memory.token_usage.values()),
        "token_breakdown": memory.token_usage
    }


# ─────────────────────────────────────────────
# REPORTER
# ─────────────────────────────────────────────

def print_report(memory: AgentMemory):
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  MULTI-AGENT RUN REPORT  │  Run ID: {memory.run_id}")
    print(sep)

    print("\n📋 PLAN:")
    for s in memory.plan:
        print(f"  {s['step_id']}. {s['title']}")

    print("\n🔄 STEP RESULTS:")
    for r, v in zip(memory.step_results, memory.verify_results):
        icon = "✅" if v.get("verdict") == "PASS" else "❌"
        retries = memory.retry_counts.get(r["step_id"], 0)
        retry_str = f"  (retried {retries}×)" if retries > 0 else ""
        print(f"  {icon} [{r['step_id']}] {r['step_title']}{retry_str}")
        print(f"       Confidence: {r.get('confidence', '?')}  │  Verify score: {v.get('score', '?')}")
        if v.get("failure_reason"):
            print(f"       ↳ Failure: {v['failure_reason'][:100]}")

    fo = memory.final_output
    if fo:
        print(f"\n📊 SUMMARY:")
        print(f"  Steps passed:  {fo['passed_steps']}/{fo['total_steps']}")
        print(f"  Avg verify:    {fo['avg_verify_score']}")
        print(f"  Total tokens:  {sum(fo['token_usage'].values())}")
        print(f"  Token split:   Planner={fo['token_usage']['planner']}  "
              f"Executor={fo['token_usage']['executor']}  "
              f"Verifier={fo['token_usage']['verifier']}")

    eval_metrics = evaluate_run(memory)
    print(f"\n📈 EVALUATION:")
    for k, v in eval_metrics.items():
        print(f"  {k:<30} {v}")

    print(f"\n📄 VERIFIED RESULTS:")
    if fo and fo["results"]:
        for r in fo["results"]:
            print(f"\n  [{r['step_id']}] {r['title']} (confidence={r['confidence']})")
            result_str = json.dumps(r["result"], indent=4) if isinstance(r["result"], dict) else str(r["result"])
            for line in result_str.splitlines():
                print(f"    {line}")
    else:
        print("  No verified results.")

    if fo and fo["unverified_results"]:
        print(f"\n⚠ UNVERIFIED RESULTS (use with caution):")
        for r in fo["unverified_results"]:
            print(f"  [{r['step_id']}] {r['title']}: {str(r['result'])[:120]}")

    print(f"\n{sep}\n")


def save_run(memory: AgentMemory, path: str = None):
    if not path:
        path = f"run_{memory.run_id}.json"
    with open(path, "w") as f:
        json.dump({
            "final_output": memory.final_output,
            "evaluation": evaluate_run(memory),
            "audit_log": memory.audit_log,
            "plan": memory.plan,
            "step_results": memory.step_results,
            "verify_results": memory.verify_results,
        }, f, indent=2)
    log.info(f"Run saved to {path}")
    return path


# ─────────────────────────────────────────────
# EXAMPLE TASK: PATIENT REPORT ANALYSIS
# ─────────────────────────────────────────────

EXAMPLE_PATIENT_REPORT = """
Patient Name: Sarah Mitchell
Age: 54
Sex: Female
Date: 2024-03-12

Chief Complaint:
Persistent fatigue for 3 months, excessive thirst, frequent urination (6-8 times/night),
blurred vision for 2 weeks, and a non-healing wound on the right foot for 6 weeks.

Vital Signs:
- Blood Pressure: 148/92 mmHg
- Heart Rate: 88 bpm
- Temperature: 98.9°F
- BMI: 31.4

Lab Results:
- Fasting Blood Glucose: 248 mg/dL (Normal: 70–99 mg/dL)
- HbA1c: 9.2% (Normal: <5.7%)
- Serum Creatinine: 1.6 mg/dL (Normal: 0.5–1.1 mg/dL)
- eGFR: 48 mL/min/1.73m² (Normal: >60)
- Urine Protein: 2+ (Normal: Negative)
- Total Cholesterol: 224 mg/dL (Normal: <200 mg/dL)
- LDL: 142 mg/dL (Normal: <100 mg/dL)
- HDL: 38 mg/dL (Normal: >50 mg/dL for women)
- Triglycerides: 198 mg/dL (Normal: <150 mg/dL)

Medications: None reported.
Family History: Father had type 2 diabetes. Mother had hypertension.
Smoking: 10 pack-year history, quit 5 years ago.
"""

EXAMPLE_TASK = "Analyze the patient report and provide a complete structured medical diagnosis including: primary diagnosis with ICD-10 code, severity assessment, identified complications, urgency level, and recommended immediate interventions."


def main():
    # Initialize orchestrator
    orchestrator = Orchestrator()

    # Run the multi-agent pipeline
    memory = orchestrator.run(
        task=EXAMPLE_TASK,
        context=EXAMPLE_PATIENT_REPORT
    )

    # Print full report
    print_report(memory)

    # Save complete run to JSON
    output_path = f"/tmp/run_{memory.run_id}.json"
    save_run(memory, output_path)
    print(f"Full run data saved to: {output_path}")


if __name__ == "__main__":
    main()
