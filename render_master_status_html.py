from __future__ import annotations

from pathlib import Path
from string import Template

import markdown


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_MD = PROJECT_ROOT / "progress" / "NEUROAID_PAST_PRESENT_FUTURE_MASTER_STATUS.md"
OUTPUT_HTML = PROJECT_ROOT / "progress" / "NEUROAID_PAST_PRESENT_FUTURE_MASTER_STATUS.html"


HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>NeuroAid: Past, Present, and Future</title>
  <style>
    :root {
      --bg: #0b1220;
      --panel: #111827;
      --panel-2: #172033;
      --text: #e5e7eb;
      --muted: #a5b4fc;
      --border: #2b364d;
      --accent: #22c55e;
      --accent-2: #38bdf8;
      --code: #0f172a;
      --shadow: 0 20px 60px rgba(0, 0, 0, 0.35);
    }

    * {
      box-sizing: border-box;
    }

    html {
      scroll-behavior: smooth;
    }

    body {
      margin: 0;
      padding: 0;
      background:
        radial-gradient(circle at top right, rgba(34, 197, 94, 0.12), transparent 25%),
        radial-gradient(circle at top left, rgba(56, 189, 248, 0.10), transparent 30%),
        var(--bg);
      color: var(--text);
      font-family: "Segoe UI", Inter, Roboto, Arial, sans-serif;
      line-height: 1.7;
    }

    .shell {
      width: min(980px, calc(100vw - 32px));
      margin: 32px auto 56px;
    }

    .toolbar {
      position: sticky;
      top: 16px;
      z-index: 10;
      display: flex;
      justify-content: flex-end;
      margin-bottom: 16px;
    }

    .print-button {
      border: 0;
      border-radius: 999px;
      padding: 12px 18px;
      background: linear-gradient(135deg, var(--accent), #16a34a);
      color: #04110a;
      font-weight: 700;
      cursor: pointer;
      box-shadow: var(--shadow);
    }

    .print-button:hover {
      filter: brightness(1.05);
    }

    .document {
      background: linear-gradient(180deg, rgba(17, 24, 39, 0.97), rgba(12, 18, 32, 0.98));
      border: 1px solid var(--border);
      border-radius: 24px;
      padding: 40px 44px 56px;
      box-shadow: var(--shadow);
    }

    h1, h2, h3, h4, h5, h6 {
      line-height: 1.25;
      margin-top: 1.6em;
      margin-bottom: 0.6em;
      color: #f8fafc;
    }

    h1 {
      font-size: 2.4rem;
      margin-top: 0;
      padding-bottom: 0.4rem;
      border-bottom: 2px solid rgba(56, 189, 248, 0.28);
    }

    h2 {
      font-size: 1.55rem;
      padding-bottom: 0.2rem;
      border-bottom: 1px solid rgba(43, 54, 77, 0.9);
    }

    h3 {
      font-size: 1.18rem;
      color: #c7d2fe;
    }

    p, li {
      font-size: 1rem;
      color: var(--text);
    }

    strong {
      color: #ffffff;
    }

    em {
      color: #dbeafe;
    }

    a {
      color: var(--accent-2);
    }

    hr {
      border: 0;
      border-top: 1px solid var(--border);
      margin: 2rem 0;
    }

    ul, ol {
      padding-left: 1.35rem;
    }

    li + li {
      margin-top: 0.28rem;
    }

    blockquote {
      margin: 1.2rem 0;
      padding: 0.9rem 1rem;
      border-left: 4px solid var(--accent);
      background: rgba(34, 197, 94, 0.08);
      border-radius: 0 12px 12px 0;
    }

    code {
      font-family: "Cascadia Code", "SFMono-Regular", Consolas, monospace;
      background: var(--code);
      border: 1px solid #1f2937;
      border-radius: 6px;
      padding: 0.15rem 0.4rem;
      color: #c4b5fd;
      font-size: 0.94em;
    }

    pre {
      overflow-x: auto;
      background: var(--code);
      border: 1px solid #1f2937;
      border-radius: 14px;
      padding: 16px 18px;
    }

    pre code {
      padding: 0;
      border: 0;
      background: transparent;
      color: #e2e8f0;
      display: block;
      white-space: pre;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      margin: 1.2rem 0;
      overflow: hidden;
      border-radius: 14px;
    }

    th, td {
      padding: 12px 14px;
      border: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }

    th {
      background: rgba(56, 189, 248, 0.08);
      color: #e0f2fe;
    }

    td {
      background: rgba(17, 24, 39, 0.55);
    }

    .footer-note {
      margin-top: 28px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
      color: #94a3b8;
      font-size: 0.92rem;
    }

    @media print {
      body {
        background: #ffffff;
        color: #111827;
      }

      .shell {
        width: 100%;
        margin: 0;
      }

      .toolbar {
        display: none;
      }

      .document {
        box-shadow: none;
        border: 0;
        border-radius: 0;
        padding: 0;
        background: #ffffff;
      }

      h1, h2, h3, h4, h5, h6,
      p, li, strong, em, blockquote, td, th {
        color: #111827 !important;
      }

      code, pre {
        color: #111827;
        background: #f8fafc;
        border-color: #cbd5e1;
      }

      a {
        color: #1d4ed8;
      }
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="toolbar">
      <button class="print-button" onclick="window.print()">Print / Save as PDF</button>
    </div>
    <article class="document">
      $content
      <div class="footer-note">
        Generated from <code>progress/NEUROAID_PAST_PRESENT_FUTURE_MASTER_STATUS.md</code>.
        Use the button above and choose <strong>Save as PDF</strong> in your browser's print dialog.
      </div>
    </article>
  </div>
</body>
</html>
"""
)


def main() -> None:
    markdown_text = SOURCE_MD.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        markdown_text,
        extensions=[
            "extra",
            "sane_lists",
            "toc",
            "fenced_code",
            "tables",
            "nl2br",
        ],
        output_format="html5",
    )
    html = HTML_TEMPLATE.substitute(content=html_body)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated: {OUTPUT_HTML}")


if __name__ == "__main__":
    main()
