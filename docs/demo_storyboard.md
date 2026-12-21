# Demo Storyboard — 3 Minutes, Terminal + README

Plain-text shot list companion to `docs/demo_script.md` (narration) and
`examples/demo_transcript_annotated.md` (annotated transcript). Total
runtime 3:00. One terminal window (~100×36, large font) and one README
view; no slides required.

| Time | Shot | On screen | Action | Key visual / number |
|---|---|---|---|---|
| 0:00–0:30 | 1. Problem | README title + "Core idea" | Static; cursor rests on "the Cox model calculates, the agent communicates" | Positioning line |
| 0:30–0:50 | 2. Architecture | README mermaid diagram | Slow scroll from diagram to repo layout | Five tools; outcome withheld |
| 0:50–1:05 | 3. Command | Clean terminal | Type `python3 demo.py LUNG1-001 LUNG1-091`, press Enter | Exact command visible |
| 1:05–1:35 | 4. Case 1 trace + report | Tool-call trace then final report, LUNG1-001 | Let output land; highlight the 98.3rd → 75.6th percentile lines in the report | −22.7-point revision; 2,165-day withheld outcome |
| 1:35–1:55 | 5. Case 2 trace + report | Tool-call trace then final report, LUNG1-091 | Highlight the 90th → 100th percentile lines in the report | +10-point revision; 441 cm³ tumor; 258-day withheld outcome |
| 1:55–2:05 | 6. Report | `examples/report_LUNG1-001.md` | `sed -n '1,40p' examples/report_LUNG1-001.md`; point at percentile lines | Auditable, tool-cited numbers |
| 2:05–2:20 | 7. Cohort result | README results table | Static on C-index row | 0.554 → 0.608 (+0.054), n=422 |
| 2:20–2:35 | 8. Scenario | README sample-size table | Point at "assumption-based scenarios, not estimates" | ρ 0.3→0.5 ≈ 17.6% saving (assumed) |
| 2:35–3:00 | 9. Limitations + close | README "Limitations" | Static; end on "Not clinical advice" | Custom features, modest C-index, single cohort |

## Production notes

- **Credential hygiene:** set `GEMINI_API_KEY` before recording; never
  type, echo, or `env`-dump it on camera. `demo.py` never prints it.
  Nothing secret reaches the terminal.
- **Pacing:** feature extraction is ~2.5 s/patient; total live run is
  well under a minute. Narrate over the wait (script 0:50–1:35); do not
  fill silence by scrolling.
- **Trace timing:** `demo.py` prints the tool-call trace when each
  patient's run completes, then the final report and the withheld
  outcome as a sanity check. Plan highlights accordingly.
- **Recording (not yet shipped):** a live asciinema attempt on
  2026-12-21 hit Gemini HTTP 503, then the free-tier per-minute quota
  (HTTP 429); recording was deferred rather than retried against the
  rate limit, and no cast file is included. To record later, outside a
  quota window: `asciinema rec -i 2 --cols 116 --rows 36 -t "Oncology
  Imaging Prognostic-Covariate Agent demo (LUNG1-001, LUNG1-091)"
  examples/demo.cast`, then run the demo command inside the recorded
  shell (use `--out-dir` to a temp directory if the committed
  `examples/` artifacts must not be overwritten). Playback:
  `asciinema play examples/demo.cast`.
- **Fallback:** if network/API fails, do not debug live — walk
  `examples/demo_transcript_annotated.md` with `examples/demo_log.txt`
  and the saved reports. See "Fallback" in `docs/demo_script.md`.
