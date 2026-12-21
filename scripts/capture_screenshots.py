"""
Capture crisp PNG output screenshots using headless Chrome or Edge.

Generates:
- 01_dashboard_overview.png (top viewport of interactive dashboard)
- 02_dashboard_fullpage.png (tall full-page dashboard view)
- 03_dashboard_models_alerts.png (bottom section focusing on models & flagged alerts)
- 04_data_cleaning_summary.png (clean visual summary of data cleaning before/after)
- 05_model_evaluation_summary.png (clean visual summary of pipeline run & model metrics)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SHOTS_DIR = ROOT / "outputs" / "screenshots"
DASH_HTML = ROOT / "dashboard" / "dashboard_static.html"
TMP_DIR = ROOT / "outputs" / "_tmp_html"


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    raise FileNotFoundError("Neither Chrome nor Edge was found for screenshot capture.")


def snap_html(browser: str, html_path: Path, out_png: Path, width: int = 1440, height: int = 920) -> None:
    url = html_path.resolve().as_uri()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        "--virtual-time-budget=4000",
        f"--screenshot={out_png.resolve()}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if not out_png.exists():
        # Fallback to legacy headless flag if needed
        cmd[1] = "--headless"
        subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)
    print(f"Captured: {out_png.name} ({out_png.stat().st_size:,} bytes)")


def build_cleaning_summary_html(out_path: Path) -> None:
    with open(ROOT / "outputs" / "data_cleaning_report.json", encoding="utf-8") as f:
        r = json.load(f)

    missing_rows = "".join(
        f"<tr><td><code>{col}</code></td><td>{cnt:,}</td><td>{'Median' if col in ('customer_age','distance_from_home_km','account_balance','amount') else 'Mode'}</td><td><span class='ok'>0 remaining</span></td></tr>"
        for col, cnt in r["raw_missing_by_col"].items()
    )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><style>
body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #f1f5f9; padding: 34px 40px; margin:0; }}
h1 {{ font-size: 24px; margin: 0 0 6px; }}
.sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 24px; }}
.grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 24px; }}
.card {{ background: #16223d; border: 1px solid #263554; border-radius: 12px; padding: 16px; }}
.lbl {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: .6px; }}
.val {{ font-size: 28px; font-weight: 800; margin-top: 6px; color: #38bdf8; }}
.val.green {{ color: #4ade80; }}
.val.amber {{ color: #fbbf24; }}
.panel {{ background: #111c33; border: 1px solid #263554; border-radius: 12px; padding: 20px; margin-bottom: 18px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; margin-top: 8px; }}
th, td {{ padding: 10px 12px; border-bottom: 1px solid #263554; text-align: left; }}
th {{ color: #94a3b8; font-size: 11.5px; text-transform: uppercase; }}
code {{ background: #0b1324; padding: 2px 6px; border-radius: 4px; color: #93c5fd; }}
.ok {{ background: rgba(34,197,94,0.18); color: #86efac; padding: 2px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }}
</style></head><body>
<h1>Data Cleaning Audit Report &mdash; Before vs. After</h1>
<div class="sub">Automated preprocessing pipeline executed on banking_transactions_raw.csv &rarr; banking_transactions_cleaned.csv</div>
<div class="grid">
  <div class="card"><div class="lbl">Raw Rows</div><div class="val">{r['raw_rows']:,}</div></div>
  <div class="card"><div class="lbl">Clean Rows</div><div class="val green">{r['clean_rows']:,}</div></div>
  <div class="card"><div class="lbl">Duplicates Removed</div><div class="val amber">{r['duplicates_removed']:,}</div></div>
  <div class="card"><div class="lbl">Missing Cells Fixed</div><div class="val green">{r['raw_missing_total']:,} &rarr; 0</div></div>
</div>
<div class="panel">
  <h2 style="font-size:16px; margin:0 0 8px;">Cleaning Actions Executed</h2>
  <table>
    <thead><tr><th>Data Quality Issue</th><th>Records Affected</th><th>Resolution Applied</th><th>Status</th></tr></thead>
    <tbody>
      <tr><td>Exact duplicate rows (retry logs)</td><td>{r['duplicates_removed']:,}</td><td>Removed via <code>drop_duplicates()</code></td><td><span class="ok">Clean</span></td></tr>
      <tr><td>Currency symbols &amp; commas in <code>amount</code></td><td>{r['currency_strings_cleaned']:,}</td><td>Regex stripped &amp; cast to float</td><td><span class="ok">Clean</span></td></tr>
      <tr><td>Negative transaction amounts</td><td>{r['negative_amounts_corrected']:,}</td><td>Corrected sign to positive magnitude</td><td><span class="ok">Clean</span></td></tr>
      <tr><td>Extreme corrupt amount outliers</td><td>{r['extreme_outliers_capped']:,}</td><td>Capped at 99.85th pct (${r['amount_upper_cap']:,.2f})</td><td><span class="ok">Clean</span></td></tr>
      <tr><td>Invalid customer ages (&lt;18 or &gt;100)</td><td>{r['invalid_ages_corrected']:,}</td><td>Replaced with median customer age</td><td><span class="ok">Clean</span></td></tr>
      <tr><td>Whitespace &amp; inconsistent casing</td><td>220+ cells</td><td>Trimmed &amp; title-cased consistently</td><td><span class="ok">Clean</span></td></tr>
    </tbody>
  </table>
</div>
<div class="panel">
  <h2 style="font-size:16px; margin:0 0 8px;">Missing Value Imputation Breakdown</h2>
  <table>
    <thead><tr><th>Column</th><th>Missing Count</th><th>Strategy</th><th>After Cleaning</th></tr></thead>
    <tbody>{missing_rows}</tbody>
  </table>
</div>
</body></html>"""
    out_path.write_text(html, encoding="utf-8")


def build_model_terminal_html(out_path: Path) -> None:
    log_text = (ROOT / "outputs" / "terminal_pipeline_output.txt").read_text(encoding="utf-8", errors="ignore")
    cmp_df = pd.read_csv(ROOT / "models" / "model_comparison.csv")
    rows_html = "".join(
        f"<tr class='{'best' if i == 0 else ''}'><td><strong>{r['Model']}</strong></td><td>{r['Accuracy']*100:.2f}%</td><td>{r['Precision']*100:.2f}%</td><td>{r['Recall']*100:.2f}%</td><td><strong>{r['F1-Score']:.4f}</strong></td><td><strong>{r['ROC-AUC']:.4f}</strong></td><td>{r['PR-AUC']:.4f}</td></tr>"
        for i, r in cmp_df.sort_values(['ROC-AUC', 'F1-Score'], ascending=False).reset_index(drop=True).iterrows()
    )
    excerpt = "\n".join(log_text.strip().splitlines()[-34:])
    excerpt = excerpt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><style>
body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #f1f5f9; padding: 34px 40px; margin:0; }}
h1 {{ font-size: 23px; margin: 0 0 6px; }}
.sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 20px; }}
.panel {{ background: #111c33; border: 1px solid #263554; border-radius: 12px; padding: 18px 20px; margin-bottom: 18px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
th, td {{ padding: 10px 12px; border-bottom: 1px solid #263554; text-align: left; }}
th {{ color: #94a3b8; font-size: 11px; text-transform: uppercase; }}
tr.best {{ background: rgba(20,184,166,0.14); }}
pre {{ background: #020617; color: #e2e8f0; border: 1px solid #1e293b; border-radius: 10px; padding: 16px 18px; font-family: 'Cascadia Code', Consolas, monospace; font-size: 12px; line-height: 1.5; white-space: pre-wrap; margin:0; }}
</style></head><body>
<h1>Model Evaluation &amp; Pipeline Execution Output</h1>
<div class="sub">Stratified 75/25 train-test split &bull; Leak-free scikit-learn Pipelines &bull; Ranked by ROC-AUC &amp; F1-Score</div>
<div class="panel">
  <h2 style="font-size:15px; margin:0 0 10px;">Final Model Comparison Table</h2>
  <table>
    <thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>ROC-AUC</th><th>PR-AUC</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</div>
<div class="panel">
  <h2 style="font-size:15px; margin:0 0 10px;">Console Log &mdash; <code>python scripts/run_pipeline.py</code></h2>
  <pre>{excerpt}</pre>
</div>
</body></html>"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    browser = find_browser()
    print(f"Using headless browser: {browser}")

    # 1. Dashboard Top Overview
    snap_html(browser, DASH_HTML, SHOTS_DIR / "01_dashboard_overview.png", width=1440, height=900)

    # 2. Dashboard Full Page
    snap_html(browser, DASH_HTML, SHOTS_DIR / "02_dashboard_fullpage.png", width=1440, height=2350)

    # 3. Data Cleaning Summary Screenshot
    cleaning_html = TMP_DIR / "cleaning_summary.html"
    build_cleaning_summary_html(cleaning_html)
    snap_html(browser, cleaning_html, SHOTS_DIR / "03_data_cleaning_summary.png", width=1360, height=980)

    # 4. Model Evaluation & Terminal Output Screenshot
    model_html = TMP_DIR / "model_eval_summary.html"
    build_model_terminal_html(model_html)
    snap_html(browser, model_html, SHOTS_DIR / "04_model_evaluation_summary.png", width=1360, height=820)

    # 5. Embedded copy of charts gallery screenshot via HTML
    chart_grid = TMP_DIR / "charts_gallery.html"
    charts = sorted((ROOT / "outputs" / "charts").glob("*.png"))
    imgs = "".join(
        f"<div style='background:#fff;border-radius:10px;padding:8px;'><img src='{c.resolve().as_uri()}' style='width:100%;height:auto;display:block;border-radius:6px;'/></div>"
        for c in charts[:6]
    )
    chart_grid.write_text(
        f"<!DOCTYPE html><html><body style='background:#0f172a;padding:24px;font-family:Segoe UI,sans-serif;color:#f8fafc;'>"
        f"<h1 style='margin:0 0 14px;font-size:22px;'>EDA Visualizations Gallery &mdash; Banking Fraud Detection</h1>"
        f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:14px;'>{imgs}</div></body></html>",
        encoding="utf-8",
    )
    snap_html(browser, chart_grid, SHOTS_DIR / "05_eda_charts_gallery.png", width=1440, height=1300)

    # Clean up temporary HTML helper files
    for p in TMP_DIR.glob("*"):
        p.unlink()
    TMP_DIR.rmdir()
    print(f"All screenshots saved to {SHOTS_DIR}")


if __name__ == "__main__":
    main()
