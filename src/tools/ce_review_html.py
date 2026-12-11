"""Render the self-contained CE review for offline reading in a browser."""

from html import escape

from markdown_it import MarkdownIt

_STYLE = """
:root {
    color-scheme: light;
    font: 16px/1.65 Inter, "Malgun Gothic", "Apple SD Gothic Neo", sans-serif;
    color: #172d38;
    background: #fff;
}
* { box-sizing: border-box; }
body { margin: 0; }
.layout {
    display: grid;
    grid-template-columns: minmax(10rem, 13rem) minmax(0, 1fr);
    gap: clamp(2rem, 4vw, 5rem);
    max-width: 96rem;
    margin: 0 auto;
    padding: 3rem clamp(1.25rem, 3vw, 4rem) 6rem;
}
nav {
    position: sticky;
    top: 1.5rem;
    align-self: start;
    max-height: calc(100vh - 3rem);
    overflow: auto;
    padding: .6rem 1rem .6rem 0;
    border-right: 1px solid #d7e0e3;
}
nav strong { display: block; margin-bottom: .65rem; }
nav ul { margin: 0; padding: 0; list-style: none; }
nav li + li { margin-top: .5rem; }
nav a { color: #36525b; font-size: .9rem; text-decoration: none; }
nav a:hover, a:focus-visible { text-decoration: underline; }
main { min-width: 0; }
h1, h2, h3, h4 { line-height: 1.32; word-break: keep-all; }
h1 { margin: 0 0 1.35rem; font-size: clamp(1.9rem, 3.1vw, 3rem); }
main h2 {
    margin: 3rem 0 1.1rem;
    padding-top: 1.1rem;
    border-top: 2px solid #a6c4c3;
    font-size: 1.65rem;
}
h3 { margin: 2rem 0 .9rem; font-size: 1.25rem; }
p { max-width: 88ch; margin: .9rem 0; }
a { color: #006764; text-underline-offset: .16em; }
img { display: block; max-width: 100%; height: auto; margin: 1.3rem 0; }
p:has(> img) { max-width: none; }
table {
    display: block;
    width: max-content;
    max-width: 100%;
    overflow: auto;
    border-spacing: 0;
    margin: 1.15rem 0;
    font-size: .88rem;
    font-variant-numeric: tabular-nums;
    scrollbar-color: #96adab #f3f6f6;
}
th, td {
    padding: .5rem .75rem;
    text-align: left;
    vertical-align: top;
    border-bottom: 1px solid #dae3e4;
}
th { background: #eaf1f1; font-weight: 650; }
tr:nth-child(even) > td { background: #f7f9f9; }
tr > :first-child { white-space: nowrap; }
details {
    min-width: 0;
    margin: .8rem 0;
    padding: .5rem .8rem;
    border: 1px solid #d1dddf;
    border-radius: .35rem;
}
summary { cursor: pointer; color: #164d51; font-weight: 650; }
details > table, details .table-scroll { max-height: min(72vh, 48rem); }
details table { width: max-content; }
details th, details td { white-space: nowrap; }
details thead th { position: sticky; top: 0; z-index: 2; }
details tr > :first-child { position: sticky; left: 0; z-index: 1; background: #f1f5f5; }
details thead th:first-child { z-index: 3; background: #e3ecec; }
pre { max-height: 28rem; overflow: auto; padding: .8rem; background: #f3f6f6; }
code, pre { font-family: "IBM Plex Mono", Consolas, monospace; font-size: .92em; }
:target { scroll-margin: 1.5rem; }
@media (max-width: 58rem) {
    .layout { display: block; padding: 1rem 1rem 3rem; }
    nav { position: static; border: 0; padding: 0 0 .8rem; margin: 0 0 1.5rem; }
    nav strong { font-size: .85rem; margin: 0 0 .25rem; }
    nav ul { display: flex; gap: 1rem; overflow-x: auto; padding: .25rem 0; }
    nav li { flex: none; }
    nav li + li { margin: 0; }
    th, td { padding: .4rem .55rem; }
}
@media print {
    .layout { display: block; padding: 0; }
    nav { display: none; }
    a { color: inherit; }
    img { break-inside: avoid; }
}
"""


def render_html(markdown: str) -> str:
    """Convert trusted, generated Markdown without fetching or rewriting its data URLs."""
    parser = MarkdownIt("commonmark", {"html": True}).enable("table")
    env = {}
    tokens = parser.parse(markdown, env)
    headings = []
    title = "BirdCam 50종 CE 백본 후보 비교"
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            label = tokens[i + 1].content
            if token.tag == "h1":
                title = label
            elif token.tag == "h2":
                anchor = f"review-section-{len(headings) + 1}"
                token.attrSet("id", anchor)
                headings.append(f'<li><a href="#{anchor}">{escape(label)}</a></li>')
    body = parser.renderer.render(tokens, parser.options, env)
    menu = "\n".join(headings)
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{escape(title)}</title>
<style>{_STYLE}</style>
</head>
<body>
<div class="layout">
<nav aria-label="보고서 목차"><strong>목차</strong><ul>{menu}</ul></nav>
<main>{body}</main>
</div>
</body>
</html>
"""
