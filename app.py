"""Local demo for the mental-health sentiment analysis project.

Run from this folder:

    python app.py

Then open http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.analyze import analyze  # noqa: E402

HOST = "127.0.0.1"
PORT = 8765

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mental health sentiment demo</title>
<style>
  :root {
    color-scheme: light;
    --ink: #1c1915;
    --muted: #5e584f;
    --line: #e4ddd2;
    --paper: #f6f3ee;
    --card: #fffdf9;
    --accent: #0f6e6b;
    --neg: #9a3b2f;
    --neu: #8a6a32;
    --pos: #1f7a45;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Georgia, "Iowan Old Style", "Palatino Linotype", serif;
    background: var(--paper);
    color: var(--ink);
  }
  main { max-width: 880px; margin: 0 auto; padding: 40px 20px 64px; }
  h1 { font-size: 2rem; font-weight: 600; margin: 0 0 8px; }
  .lead { color: var(--muted); margin: 0 0 24px; line-height: 1.5; }
  textarea {
    width: 100%;
    min-height: 140px;
    padding: 14px 16px;
    border: 1px solid var(--line);
    border-radius: 12px;
    background: var(--card);
    font: 1.05rem/1.45 Georgia, serif;
    resize: vertical;
  }
  .row { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 16px; }
  button, .chip {
    border: 1px solid var(--line);
    background: var(--card);
    color: var(--ink);
    border-radius: 999px;
    padding: 8px 14px;
    font: 0.92rem/1.2 Georgia, serif;
    cursor: pointer;
  }
  button.primary {
    background: var(--accent);
    color: white;
    border-color: var(--accent);
  }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 18px 18px 8px;
  }
  .card h2 { margin: 0 0 6px; font-size: 1.05rem; }
  .big { font-size: 1.7rem; margin: 8px 0; }
  .muted { color: var(--muted); font-size: 0.92rem; }
  .bar { display: grid; grid-template-columns: 148px 1fr 56px; gap: 8px; align-items: center; margin: 8px 0; font-size: 0.92rem; }
  .track { height: 8px; background: #efeae3; border-radius: 99px; overflow: hidden; }
  .fill { height: 100%; background: var(--accent); }
  .error { color: var(--neg); min-height: 1.2em; }
  .note { margin-top: 22px; color: var(--muted); font-size: 0.9rem; line-height: 1.45; }
  @media (max-width: 720px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
  <h1>Mental health sentiment demo</h1>
  <p class="lead">Type a short statement. VADER scores the emotional tone. A linear SVM, trained on 42,144 labelled posts, picks the closest of seven categories. The two often disagree, because VADER only reads word tone.</p>
  <textarea id="text" placeholder="Write a sentence about how someone is feeling..."></textarea>
  <div class="row" id="examples"></div>
  <div class="row">
    <button class="primary" id="go" type="button">Analyze</button>
  </div>
  <p class="error" id="error"></p>
  <div class="grid" id="results" hidden>
    <section class="card">
      <h2>Emotional tone</h2>
      <p class="muted">VADER, scored on the original wording</p>
      <p class="big" id="sentiment"></p>
      <p class="muted">Compound score <span id="compound"></span> (from −1 to +1)</p>
      <div id="tone-bars"></div>
    </section>
    <section class="card">
      <h2>Closest category</h2>
      <p class="muted">Linear SVM on cleaned text. A higher score is closer to that label.</p>
      <p class="big" id="status"></p>
      <div id="rank"></div>
    </section>
  </div>
  <p class="note" id="note">This is a class project demo, not a diagnosis. Labels come from public online posts, not from a clinician. If you are in crisis, call or text 988.</p>
</main>
<script>
const examples = [
  "I had a calm day and enjoyed lunch with a friend.",
  "My heart is racing and I cannot stop worrying about everything.",
  "I have felt empty and tired for weeks, and nothing feels worth doing.",
  "Work has been overwhelming and I feel completely burned out."
];
const text = document.getElementById("text");
const examplesRow = document.getElementById("examples");
examples.forEach((sample) => {
  const button = document.createElement("button");
  button.className = "chip";
  button.type = "button";
  button.textContent = sample.slice(0, 42) + "...";
  button.addEventListener("click", () => { text.value = sample; analyze(); });
  examplesRow.appendChild(button);
});

function bar(label, value, width) {
  const safe = Math.max(0, Math.min(100, width));
  return `<div class="bar"><span>${label}</span><div class="track"><div class="fill" style="width:${safe}%"></div></div><span>${value}</span></div>`;
}

async function analyze() {
  const error = document.getElementById("error");
  error.textContent = "";
  const response = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: text.value })
  });
  const data = await response.json();
  if (!response.ok) {
    document.getElementById("results").hidden = true;
    error.textContent = data.error || "Something went wrong.";
    return;
  }
  document.getElementById("results").hidden = false;
  document.getElementById("sentiment").textContent = data.sentiment;
  document.getElementById("compound").textContent = data.compound.toFixed(3);
  document.getElementById("tone-bars").innerHTML = [
    bar("Positive", data.positive, data.positive * 100),
    bar("Neutral", data.neutral, data.neutral * 100),
    bar("Negative", data.negative, data.negative * 100)
  ].join("");
  document.getElementById("status").textContent = data.status;
  const scores = data.ranking.map((item) => item.score);
  const min = Math.min(...scores);
  const max = Math.max(...scores);
  const span = Math.max(0.01, max - min);
  document.getElementById("rank").innerHTML = data.ranking.map((item) => {
    return bar(item.label, item.score, ((item.score - min) / span) * 100);
  }).join("");
}

document.getElementById("go").addEventListener("click", analyze);
text.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") analyze();
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} {fmt % args}")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        self._send(404, b"Not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/analyze":
            self._send(404, b"Not found", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
            result = analyze(str(payload.get("text", "")))
        except ValueError as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self._send(400, body, "application/json")
            return
        except Exception as exc:  # noqa: BLE001
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self._send(500, body, "application/json")
            return
        self._send(200, json.dumps(result).encode("utf-8"), "application/json")


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Demo running at http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
