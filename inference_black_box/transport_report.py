"""Render a deterministic offline report from the real loopback exercise."""

from __future__ import annotations

from html import escape

from .loopback_probe import exercise

_CASES = (
    ("ok", "Text and stop; body length matches"),
    ("busy", "HTTP 503"),
    ("clean-eof", "Text; body length matches, no stop"),
    ("short-body", "Text; body shorter than declared"),
    ("short-after-stop", "Text and stop; body shorter than declared"),
    ("provider-error", "Text and provider error; body length matches"),
)


def render(result: dict) -> str:
    requests = result["requests"]
    if set(requests) != {case for case, _ in _CASES}:
        raise ValueError("report and loopback cases differ")
    visible = sum(row["first_visible_ms"] is not None for row in requests.values())
    complete = sum(row["completion_ms"] is not None for row in requests.values())
    rows = []
    for case, observation in _CASES:
        row = requests[case]
        has_text = "Yes" if row["first_visible_ms"] is not None else "No"
        has_completion = "Yes" if row["completion_ms"] is not None else "No"
        rows.append(
            f'<tr id="{case}"><th scope="row">{escape(observation)}</th>'
            f"<td>{has_text}</td><td>{has_completion}</td>"
            f"<td><code>{escape(row['status'])}</code></td></tr>"
        )
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inference response integrity | Inference Black Box</title>
<style>
body{margin:0;background:#101a29;color:#f1f6fc;font:1rem/1.55 system-ui,sans-serif}
main{max-width:58rem;margin:auto;padding:2rem 1rem 3rem}
a{color:#9bd8ff} a:focus-visible,.table:focus-visible{outline:3px solid #ffd17a}
h1{line-height:1.12;font-size:clamp(2rem,6vw,3.5rem);margin-bottom:.5rem}
.score{display:flex;flex-wrap:wrap;gap:1rem;margin:1.5rem 0}
.score p{margin:0;background:#1d2e43;padding:.8rem 1rem;border-radius:.6rem}
strong{color:#bce7ff} .table{overflow:auto}
table{border-collapse:collapse;width:100%;min-width:36rem}
caption{text-align:left;font-weight:bold;margin:.25rem 0 .6rem}
th,td{text-align:left;border-bottom:1px solid #667991;padding:.65rem}
thead{background:#1d2e43} tr:target{background:#324766;scroll-margin:1rem}
small{color:#c3d2e3}
</style>
</head>
<body><main>
<a href="index.html">Scheduler replay console</a>
<h1>Visible text isn’t a complete response</h1>
<p>Six requests went through a local fixed-length HTTP/1.1 server emitting synthetic
server-sent events. The report shows what the client actually observed.</p>
<div class="score">
""" + f"""<p><strong>{visible}/{len(requests)}</strong> received visible text</p>
<p><strong>{complete}/{len(requests)}</strong> completed</p>
</div>
<p><a href="#short-after-stop">Inspect the stop followed by a short body</a>.
Classify it separately from a clean EOF without a stop or an explicit provider error.</p>
<div class="table" tabindex="0" role="region" aria-label="Response evidence">
<table><caption>Transport and application outcomes</caption>
<thead><tr><th scope="col">Scenario</th><th scope="col">Visible text</th>
<th scope="col">Completed</th><th scope="col">Classification</th></tr></thead>
<tbody>
{chr(10).join(rows)}
</tbody></table></div>
<p><small>Local transport fixture only. No raw output or wall-clock timings are
included. No live model, external provider, HTTP/2 or chunked-body coverage.</small></p>
</main></body>
</html>
"""


if __name__ == "__main__":
    print(render(exercise()), end="")
