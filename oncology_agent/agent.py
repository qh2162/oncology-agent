"""Function-calling agent loop: Gemini decides tool order, code executes.

Transcript events are recorded for demo/audit: user prompt, each tool call
with arguments, each tool result, and the final report text.
"""
from __future__ import annotations

import json

from .config import Paths
from .gemini_client import GeminiClient
from .tools import OncologyTools, tool_declarations

SYSTEM_INSTRUCTION = (
    "You are an oncology imaging prognostic-analysis agent (research demo on "
    "public TCIA NSCLC-Radiomics data). You must obtain all data through tools: "
    "call load_patient, extract_features_from_dicom, cox_risk_score, "
    "cohort_percentile, and generate_report in order, then write the final "
    "structured report in English from the tool-returned numbers. Do not judge "
    "risk by intuition; trust the Cox model scores. Do not invent data that was "
    "not provided, and do not speculate about the patient's actual survival."
)


class OncologyAgent:
    """Function-calling loop over OncologyTools, with a full transcript."""

    def __init__(self, paths: Paths, model: str | None = None):
        self.tools = OncologyTools(paths)
        self.client = GeminiClient(model=model) if model else GeminiClient()
        self.transcript: list[dict] = []

    def run(self, patient_id: str, max_steps: int = 12) -> str:
        """Run one patient end to end; return the final report text."""
        prompt = (
            f"Analyze patient {patient_id}: load the clinical information, extract "
            "imaging features from DICOM, compute Cox risk scores and cohort "
            "percentiles, and produce a structured prognostic report in English."
        )
        self.transcript.append({"event": "user", "text": prompt})
        contents = [{"role": "user", "parts": [{"text": prompt}]}]
        declarations = tool_declarations()

        for _ in range(max_steps):
            content = self.client.generate(
                contents, tools=declarations, system_instruction=SYSTEM_INSTRUCTION
            )
            contents.append(content)  # verbatim: preserves thought signatures
            calls = [p["functionCall"] for p in content.get("parts", []) if "functionCall" in p]
            if not calls:
                text = "".join(p.get("text", "") for p in content.get("parts", [])).strip()
                self.transcript.append({"event": "final_report", "text": text})
                return text
            response_parts = []
            for call in calls:
                name, args = call["name"], call.get("args", {})
                self.transcript.append({"event": "tool_call", "name": name, "args": args})
                result = self.tools.dispatch(name, args)
                self.transcript.append(
                    {"event": "tool_result", "name": name, "result": result}
                )
                part = {"functionResponse": {"name": name, "response": result}}
                if call.get("id"):
                    part["functionResponse"]["id"] = call["id"]
                response_parts.append(part)
            contents.append({"role": "user", "parts": response_parts})
        raise RuntimeError(f"agent exceeded {max_steps} steps without a final report")

    def transcript_markdown(self, patient_id: str) -> str:
        """Render the recorded transcript as an auditable Markdown log."""
        lines = [f"# Agent run transcript: {patient_id}", ""]
        for ev in self.transcript:
            if ev["event"] == "user":
                lines += ["## User instruction", "", ev["text"], ""]
            elif ev["event"] == "tool_call":
                lines += [f"## Tool call: `{ev['name']}`", "",
                          "```json",
                          json.dumps(ev["args"], ensure_ascii=False, indent=2),
                          "```", ""]
            elif ev["event"] == "tool_result":
                lines += [f"### Tool result: `{ev['name']}`", "",
                          "```json",
                          json.dumps(ev["result"], ensure_ascii=False, indent=2, default=str),
                          "```", ""]
            elif ev["event"] == "final_report":
                lines += ["## Final report (Gemini, from tool-returned numbers)",
                          "", ev["text"], ""]
        return "\n".join(lines)
