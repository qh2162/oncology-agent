#!/usr/bin/env python3
"""End-to-end demo: DICOM -> radiomics -> Cox risk -> deterministic report.

Usage:
  python3 demo.py                          # LUNG1-001
  python3 demo.py LUNG1-001 LUNG1-091      # both contrast cases
  python3 demo.py --data-root /path/to/nsclc-radiomics LUNG1-001

Requires a local TCIA NSCLC-Radiomics download (see data/README.md).
The default report is deterministic and authoritative: tools run in
code and no model is called, so no Gemini credential is needed.
--llm-commentary additionally enables optional non-authoritative
model commentary (requires $GEMINI_API_KEY, your own API key),
appended after the deterministic report.
Transcripts and reports are written to examples/ (override with --out-dir).
Survival outcomes are never shown to the agent; they are printed afterwards
only as a sanity check.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oncology_agent import OncologyAgent, Paths  # noqa: E402


def withheld_outcome(paths: Paths, patient_id: str) -> str:
    """Post-hoc sanity check only; never shown to the agent."""
    with open(paths.clinical_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("PatientID") == patient_id:
                return (f"survival={row['Survival.time']}d "
                        f"event={row['deadstatus.event']}")
    return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("patients", nargs="*", default=["LUNG1-001"])
    ap.add_argument("--data-root", default=None,
                    help="local NSCLC-Radiomics download root")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "examples"))
    ap.add_argument("--model", default=None, help="Gemini model override")
    ap.add_argument("--llm-commentary", action="store_true",
                    help="enable optional non-authoritative LLM research "
                         "commentary after the deterministic report "
                         "(default: disabled, no model call)")
    ap.add_argument("--fail-closed", action="store_true",
                    help="with --llm-commentary, raise instead of "
                         "omitting commentary that fails label-bound "
                         "validation")
    args = ap.parse_args()

    paths = Paths.resolve(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for patient_id in args.patients:
        print(f"\n{'=' * 72}\n{patient_id}: DICOM -> features -> Cox -> Agent report\n{'=' * 72}")
        agent = OncologyAgent(paths, model=args.model)
        report = agent.run(
            patient_id,
            on_validation_failure="fail_closed" if args.fail_closed
            else "fallback",
            llm_commentary=args.llm_commentary)
        for ev in agent.transcript:
            if ev["event"] == "tool_call":
                print(f"[tool call] {ev['name']}({ev['args']})")
            elif ev["event"] == "tool_result":
                r = ev["result"]
                note = r.get("error") or (
                    f"ok ({r.get('_elapsed_seconds', '?')}s)"
                )
                print(f"[tool result] {ev['name']}: {note}")
        print("\n--- final report ---\n")
        print(report)
        transcript_path = out_dir / f"transcript_{patient_id}.md"
        report_path = out_dir / f"report_{patient_id}.md"
        transcript_path.write_text(agent.transcript_markdown(patient_id), encoding="utf-8")
        report_path.write_text(
            f"# Prognostic report: {patient_id}\n\n"
            f"Research demo on public TCIA NSCLC-Radiomics data. "
            f"Not clinical advice.\n\n{report}\n",
            encoding="utf-8",
        )
        print(f"\n[saved] {transcript_path}")
        print(f"[saved] {report_path}")
        print(f"[withheld outcome, sanity check only] "
              f"{withheld_outcome(paths, patient_id)}")


if __name__ == "__main__":
    main()
