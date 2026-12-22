"""Build a local HTML dashboard from saved benchmark summaries."""
from __future__ import annotations

import html
import json
from pathlib import Path
from urllib.parse import quote


def write_history(root: Path, destination: Path) -> int:
    """Render one row per candidate model and keep separate suite revisions filterable."""
    import os

    rows = []
    for summary in sorted(root.rglob("tts_benchmark_summary.json")):
        data = json.loads(summary.read_text(encoding="utf-8"))
        suite = str(data.get("suite_sha256") or data.get("suite_path") or "")
        date = data.get("provenance", {}).get("generated_at_utc", "")
        report = summary.with_name("tts_benchmark_report.md")
        link = quote(os.path.relpath(report if report.is_file() else summary, destination.parent))
        for model in data.get("models", []):
            scores = model["overall"]
            rows.append((date, suite, model["model"], scores, link))
    page_rows = []
    groups = sorted({row[1] for row in rows})
    for date, suite, model, scores, link in sorted(rows, key=lambda row: row[0], reverse=True):
        numbers = []
        for key in ("cer_surface_micro", "cer_reading_micro", "sim_centroid_mean", "speaker_margin_mean",
                    "utmosv2_mean", "audiobox_pq_mean", "rtf_median"):
            value = scores.get(key)
            numbers.append(f"{value:.4f}" if isinstance(value, (int, float)) else "—")
        cells = [date, suite, model, f"{scores['n_evaluated']}/{scores['n_expected']}", *numbers]
        page_rows.append(
            f'<tr data-suite="{groups.index(suite)}">'
            + "".join(f"<td>{html.escape(cell)}</td>" for cell in cells)
            + f'<td><a href="{link}">Report</a></td></tr>'
        )
    options = "".join(f'<option value="{i}">{html.escape(suite)}</option>' for i, suite in enumerate(groups))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TTS benchmark history</title>
<style>
body {{font: 15px system-ui; margin: 2rem; color: #172235; background: #f7f9fc}}
h1 {{font-size: 1.6rem}} .results {{overflow-x: auto; margin-top: 1rem}}
table {{border-collapse: collapse; background: white; width: 100%}}
th,td {{padding: .7rem; border-bottom: 1px solid #dce3ec; text-align: left}}
td:nth-child(2) {{overflow-wrap: anywhere; max-width: 12rem}}
</style>
<h1>TTS benchmark history</h1>
<label>Suite <select id="suite"><option value="">All suites</option>{options}</select></label>
<div class="results"><table>
<tr><th>Run</th><th>Suite revision</th><th>Model</th><th>Coverage</th>
<th>CER</th><th>Reading CER</th><th>Speaker SIM</th><th>Speaker margin</th>
<th>UTMOSv2</th><th>Audiobox PQ</th><th>RTF</th><th>Details</th></tr>
{''.join(page_rows)}
</table></div>
<script>
const suite = document.getElementById('suite');
suite.addEventListener('change', () => {{
  document.querySelectorAll('tr[data-suite]').forEach(row => {{
    row.hidden = Boolean(suite.value && suite.value !== row.dataset.suite);
  }});
}});
</script>
""", encoding="utf-8")
    return len(rows)
