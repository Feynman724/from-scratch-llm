#!/usr/bin/env python3
"""
Generate portable Markdown and a drop-in blog.oppenheimer123.xyz-styled standalone HTML preview
from the master experimental report.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_MD = REPO_ROOT / "reports" / "from_scratch_llm_blog_report.md"
PORTABLE_MD = REPO_ROOT / "reports" / "from_scratch_llm_blog_report.md"
HTML_OUT = REPO_ROOT / "reports" / "blog_post_preview.html"
FIGURES_DIR = REPO_ROOT / "figures"


def make_portable_markdown(raw_md: str) -> str:
    """Ensure image paths point relatively to ../figures/."""
    return re.sub(
        r"(?:\.\./figures/|/[^)]+/)?(fig\d+_[a-zA-Z0-9_]+\.png)",
        r"../figures/\1",
        raw_md,
    )


class InlineRenderer:
    """Render inline Markdown safely while preserving inline code, HTML <br>, and LaTeX math."""

    def render(self, text: str) -> str:
        tokens: list[str] = []

        def stash(rendered: str) -> str:
            key = f"\x00TOK{len(tokens)}\x00"
            tokens.append(rendered)
            return key

        # 1. Preserve literal <br> / <br/>
        text = re.sub(r"<br\s*/?>", lambda _: stash("<br>"), text)

        # 2. Inline code spans `...`
        def repl_code(m: re.Match[str]) -> str:
            return stash(f"<code>{html.escape(m.group(1))}</code>")

        text = re.sub(r"`([^`]+)`", repl_code, text)

        # 3. Display math $$...$$ inside inline context (defensive)
        def repl_dmath(m: re.Match[str]) -> str:
            inner = html.escape(m.group(1).strip())
            return stash(f'<span class="math-inline">\\({inner}\\)</span>')

        text = re.sub(r"\$\$(.+?)\$\$", repl_dmath, text)

        # 4. Inline math $...$ (non-greedy, not starting/ending with space when avoidable, skip \$)
        def repl_imath(m: re.Match[str]) -> str:
            inner = html.escape(m.group(1))
            return stash(f"\\({inner}\\)")

        text = re.sub(r"(?<!\\)\$(?!\$)([^\n$]+?)(?<!\\)\$", repl_imath, text)

        # 5. Markdown links [label](url)
        def repl_link(m: re.Match[str]) -> str:
            label = self.render(m.group(1))
            href = html.escape(m.group(2), quote=True)
            return stash(f'<a href="{href}">{label}</a>')

        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

        # 6. Escape remaining raw HTML characters
        text = html.escape(text)

        # 7. Escaped literal dollar \$ -> $
        text = text.replace("\\$", "$")

        # 8. Bold **...** then italic *...*
        text = re.sub(r"\*\*([^*]+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", text)

        # 9. Restore stashed HTML tokens (iterate in reverse in case of nested links)
        for idx in range(len(tokens) - 1, -1, -1):
            text = text.replace(f"\x00TOK{idx}\x00", tokens[idx])
        return text


def slugify(heading: str, idx: int) -> str:
    clean = re.sub(r"[`*$\\{}]", "", heading)
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "-", clean).strip("-").lower()
    return f"sec-{idx}-{ascii_part}" if ascii_part else f"sec-{idx}"


def parse_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [cell.strip() for cell in s.split("|")]


def parse_alignments(sep_line: str) -> list[str]:
    aligns: list[str] = []
    for cell in parse_table_row(sep_line):
        c = cell.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def markdown_to_html(md_text: str) -> tuple[str, str, list[tuple[str, str, int]]]:
    """Convert report Markdown to (title, article_html, toc_entries)."""
    inline = InlineRenderer()
    lines = md_text.splitlines()
    n = len(lines)
    i = 0

    title = "从零手搓现代语言模型"
    toc: list[tuple[str, str, int]] = []
    out: list[str] = []
    sec_counter = 0

    # Extract H1 title if first non-empty line is `# ...`
    while i < n and not lines[i].strip():
        i += 1
    if i < n and lines[i].startswith("# "):
        title = lines[i][2:].strip()
        i += 1

    # Capture optional top metadata blockquote card
    while i < n and not lines[i].strip():
        i += 1
    meta_lines: list[str] = []
    if i < n and lines[i].startswith("> "):
        while i < n and lines[i].startswith(">"):
            meta_lines.append(lines[i][1:].strip())
            i += 1
        meta_html = "<br>".join(inline.render(m.rstrip(" ")) for m in meta_lines if m)
        out.append(f'<div class="meta-card">{meta_html}</div>')

    # Skip leading horizontal rule immediately after metadata card
    while i < n and (not lines[i].strip() or lines[i].strip() == "---"):
        i += 1

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            out.append("<hr>")
            i += 1
            continue

        # Display math block $$ ... $$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                math_body = stripped[2:-2].strip()
                i += 1
            else:
                buf = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    buf.append(lines[i])
                    i += 1
                if i < n:
                    buf.append(lines[i].strip()[:-2])
                    i += 1
                math_body = "\n".join(buf).strip()
            out.append(f'<div class="math">\\[{html.escape(math_body)}\\]</div>')
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            buf: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            if i < n:
                i += 1
            code_body = html.escape("\n".join(buf))
            cls = ' class="bib"' if lang == "bibtex" else ""
            out.append(
                f'<pre{cls}><button class="copy" type="button">Copy</button><code>{code_body}</code></pre>'
            )
            continue

        # Headings (##, ###, ####)
        m_head = re.match(r"^(#{2,4})\s+(.+)$", stripped)
        if m_head:
            level = len(m_head.group(1))
            raw_heading = m_head.group(2).strip()
            sec_counter += 1
            hid = slugify(raw_heading, sec_counter)
            rendered_heading = inline.render(raw_heading)
            if level in (2, 3):
                # Strip inline math/code syntax lightly for clean TOC label
                toc_label = re.sub(r"\$([^$]+)\$", r"\1", raw_heading)
                toc_label = toc_label.replace("`", "")
                toc.append((hid, toc_label, level))
            out.append(f'<h{level} id="{hid}">{rendered_heading}</h{level}>')
            i += 1
            continue

        # Standalone image ![caption](src)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            caption = m_img.group(1).strip()
            src = html.escape(m_img.group(2).strip(), quote=True)
            alt = html.escape(caption, quote=True)
            fig_id = Path(m_img.group(2).strip()).stem
            out.append(
                f'<figure class="fig" id="fig-{html.escape(fig_id)}">'
                f'<div class="fig-img"><img src="{src}" alt="{alt}" loading="lazy"></div>'
                f"<figcaption>{inline.render(caption)}</figcaption>"
                f"</figure>"
            )
            i += 1
            continue

        # Blockquote / GitHub Alert
        if stripped.startswith(">"):
            bq_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            m_alert = re.match(r"^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]$", bq_lines[0])
            if m_alert:
                kind = m_alert.group(1).lower()
                body = " ".join(x for x in bq_lines[1:] if x)
                out.append(
                    f'<aside class="callout callout-{kind}"><p>{inline.render(body)}</p></aside>'
                )
            else:
                body = "<br>".join(inline.render(x) for x in bq_lines if x)
                out.append(f"<blockquote><p>{body}</p></blockquote>")
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            headers = parse_table_row(lines[i])
            aligns = parse_alignments(lines[i + 1])
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(parse_table_row(lines[i]))
                i += 1
            th_html = "".join(
                f'<th style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">'
                f"{inline.render(h)}</th>"
                for idx, h in enumerate(headers)
            )
            tr_list: list[str] = []
            for r_idx, row in enumerate(rows):
                cls = "odd" if r_idx % 2 == 0 else "even"
                td_html = "".join(
                    f'<td style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">'
                    f"{inline.render(cell)}</td>"
                    for idx, cell in enumerate(row)
                )
                tr_list.append(f'<tr class="{cls}">{td_html}</tr>')
            out.append(
                '<div class="tw"><table>'
                f"<thead><tr>{th_html}</tr></thead>"
                f"<tbody>{''.join(tr_list)}</tbody>"
                "</table></div>"
            )
            continue

        # Unordered or Ordered Lists (with 1 level of nested items supported)
        m_ul = re.match(r"^(\s*)[-*]\s+(.+)$", line)
        m_ol = re.match(r"^(\s*)\d+\.\s+(.+)$", line)
        if m_ul or m_ol:
            root_tag = "ul" if m_ul else "ol"
            items: list[tuple[str, list[str], str | None]] = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    break
                cur_ul = re.match(r"^(\s*)[-*]\s+(.+)$", cur)
                cur_ol = re.match(r"^(\s*)\d+\.\s+(.+)$", cur)
                if cur_ul and len(cur_ul.group(1)) == 0 and root_tag == "ul":
                    items.append((cur_ul.group(2).strip(), [], None))
                    i += 1
                elif cur_ol and len(cur_ol.group(1)) == 0 and root_tag == "ol":
                    items.append((cur_ol.group(2).strip(), [], None))
                    i += 1
                elif (cur_ul or cur_ol) and len((cur_ul or cur_ol).group(1)) >= 2 and items:
                    sub_m = cur_ul or cur_ol
                    sub_tag = "ul" if cur_ul else "ol"
                    main_txt, subs, existing_tag = items[-1]
                    subs.append(sub_m.group(2).strip())
                    items[-1] = (main_txt, subs, existing_tag or sub_tag)
                    i += 1
                else:
                    break
            li_parts: list[str] = []
            for main_txt, subs, sub_tag in items:
                inner = inline.render(main_txt)
                if subs and sub_tag:
                    sub_html = "".join(f"<li>{inline.render(s)}</li>" for s in subs)
                    inner += f"<{sub_tag}>{sub_html}</{sub_tag}>"
                li_parts.append(f"<li>{inner}</li>")
            out.append(f"<{root_tag}>{''.join(li_parts)}</{root_tag}>")
            continue

        # Normal paragraph (collect consecutive non-special lines)
        p_lines: list[str] = []
        while i < n:
            cur = lines[i]
            s = cur.strip()
            if (
                not s
                or s == "---"
                or s.startswith("$$")
                or s.startswith("```")
                or s.startswith(">")
                or s.startswith("|")
                or re.match(r"^#{1,4}\s+", s)
                or re.match(r"^!\[[^\]]*\]\([^)]+\)$", s)
                or re.match(r"^[-*]\s+", cur)
                or re.match(r"^\d+\.\s+", cur)
            ):
                break
            p_lines.append(s)
            i += 1
        out.append(f"<p>{inline.render(' '.join(p_lines))}</p>")

    return title, "\n".join(out), toc


HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN" data-reading="zh">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{title} · Feynman Sun</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Google+Sans+Code:wght@400;500&family=Hanken+Grotesk:wght@400;500;600;700&family=Noto+Sans+SC:wght@400;500;600;700&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{delimiters:[{{left:'\\\\[',right:'\\\\]',display:true}},{{left:'\\\\(',right:'\\\\)',display:false}}],throwOnError:false}});"></script>
  <style>
    /* ===== blog.oppenheimer123.xyz exact design tokens ===== */
    :root {{
      --bg:#FAF8F3; --bg-2:#F0EDE5; --card:#FFFDF9; --paper:#F4F1E9;
      --ink:#202124; --ink-2:#3C4043; --ink-3:#5F6368; --ink-4:#80868B;
      --line:#E6E2D8; --line-2:#EFECE4; --accent:#1A73E8; --accent-soft:rgba(26,115,232,.08); --link-line:rgba(26,115,232,.35);
      --sel:#D2E3FC;
      --c1:#2A78D6; --c2:#EB6834; --c3:#1BAF7A; --c0:#9AA0A6;
      --sans:"Hanken Grotesk","PingFang SC","Hiragino Sans GB","Noto Sans SC","Microsoft YaHei","Helvetica Neue",Arial,sans-serif;
      --mono:"Google Sans Code","JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
      --w:1080px; --read:760px; --r:10px;
      color-scheme:light;
    }}
    @media (prefers-color-scheme:dark) {{
      :root:not([data-theme="light"]) {{
        --bg:#17181A; --bg-2:#232427; --card:#1C1D20; --paper:#1F2023;
        --ink:#E8EAED; --ink-2:#C4C7C5; --ink-3:#9AA0A6; --ink-4:#80868B;
        --line:#33353A; --line-2:#26282B; --accent:#8AB4F8; --accent-soft:rgba(138,180,248,.12); --link-line:rgba(138,180,248,.4);
        --sel:#2D4A77;
        color-scheme:dark;
      }}
    }}
    :root[data-theme="dark"] {{
      --bg:#17181A; --bg-2:#232427; --card:#1C1D20; --paper:#1F2023;
      --ink:#E8EAED; --ink-2:#C4C7C5; --ink-3:#9AA0A6; --ink-4:#80868B;
      --line:#33353A; --line-2:#26282B; --accent:#8AB4F8; --accent-soft:rgba(138,180,248,.12); --link-line:rgba(138,180,248,.4);
      --sel:#2D4A77;
      color-scheme:dark;
    }}
    * {{ box-sizing:border-box }}
    html {{ -webkit-text-size-adjust:100%; scroll-behavior:smooth }}
    body {{ margin:0; background:var(--bg); color:var(--ink); font:400 16px/1.6 var(--sans); -webkit-font-smoothing:antialiased; text-rendering:optimizeLegibility }}
    ::selection {{ background:var(--sel) }}
    a {{ color:inherit; text-decoration:none }}
    img {{ max-width:100%; display:block }}
    .wrap {{ max-width:var(--w); margin:0 auto; padding:0 clamp(16px,4vw,40px) }}

    /* header & progress */
    .progress {{ position:fixed; top:0; left:0; height:2px; background:var(--accent); width:0; z-index:10 }}
    .top {{ position:sticky; top:0; z-index:5; background:color-mix(in srgb,var(--bg) 86%,transparent); backdrop-filter:saturate(1.4) blur(12px); -webkit-backdrop-filter:saturate(1.4) blur(12px); border-bottom:1px solid transparent; transition:border-color .2s }}
    .top.scrolled {{ border-bottom-color:var(--line) }}
    .top .wrap {{ display:flex; align-items:center; justify-content:space-between; height:64px }}
    .brand {{ display:flex; align-items:center; gap:10px; font-weight:600; font-size:17px; letter-spacing:-.01em }}
    .brand-dot {{ width:22px; height:22px; border-radius:6px; background:linear-gradient(135deg,var(--c1),var(--c2) 55%,var(--c3)) }}
    .nav {{ display:flex; align-items:center; gap:4px }}
    .nav a {{ font-size:15px; font-weight:500; color:var(--ink-2); padding:6px 12px; border-radius:999px; transition:color .15s,background .15s }}
    .nav a:hover, .nav a.on {{ color:var(--ink); background:var(--bg-2) }}
    .icon-btn {{ width:36px; height:36px; display:grid; place-items:center; border:0; background:none; color:var(--ink-2); border-radius:999px; cursor:pointer }}
    .icon-btn:hover {{ background:var(--bg-2); color:var(--ink) }}

    /* post layout */
    .post-wrap {{ max-width:1120px; display:grid; grid-template-columns:200px minmax(0,var(--read)); gap:clamp(28px,5vw,60px); justify-content:center }}
    .post-main {{ min-width:0; grid-column:2 }}
    .post-hero {{ padding:clamp(28px,5vw,48px) 0 28px }}
    .crumb {{ display:flex; gap:8px; align-items:center; font-size:13.5px; font-weight:500; color:var(--ink-3); margin-bottom:24px }}
    .crumb a {{ color:var(--ink) }}
    .crumb a:hover {{ color:var(--accent) }}
    .post-top {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px }}
    .post-top .date {{ font-size:14px; font-weight:500; color:var(--ink-2) }}
    .tags {{ display:flex; flex-wrap:wrap; gap:6px }}
    .tag {{ font-size:12.5px; font-weight:500; padding:2px 9px; border-radius:6px; background:var(--bg-2); color:var(--ink-2) }}
    .post-hero h1 {{ font-size:clamp(28px,3.8vw,40px); line-height:1.22; letter-spacing:-.01em; margin:0 0 18px; font-weight:600; color:var(--ink); text-wrap:balance }}
    .byline {{ display:flex; flex-wrap:wrap; align-items:center; gap:6px 10px; font-size:14px; color:var(--ink-2); font-weight:500 }}
    .byline .dot-sep {{ color:var(--ink-4) }}

    /* sticky TOC */
    .toc {{ grid-column:1; grid-row:1; position:sticky; top:88px; align-self:start; margin-top:clamp(110px,12vw,160px); font-size:13px; max-height:calc(100vh - 120px); overflow:auto; scrollbar-width:none }}
    .toc a {{ display:block; padding:4px 0 4px 12px; border-left:1px solid var(--line); color:var(--ink-3); line-height:1.45; transition:color .15s }}
    .toc a.l3 {{ padding-left:22px; font-size:12px; color:var(--ink-4) }}
    .toc a:hover {{ color:var(--ink) }}
    .toc a.on {{ color:var(--ink); font-weight:600; border-left:2px solid var(--accent); padding-left:11px }}
    @media (max-width:1020px) {{ .post-wrap {{ grid-template-columns:minmax(0,1fr) }} .post-main {{ grid-column:1 }} .toc {{ display:none }} }}

    /* prose */
    .prose {{ font-size:17px; line-height:1.86; letter-spacing:.01em; color:var(--ink-2); word-break:break-word; counter-reset:fig }}
    .prose p, .prose ul, .prose ol, .prose pre, .prose .tw {{ margin:0 0 1.25em }}
    .prose h2 {{ font-size:25px; line-height:1.35; margin:2.2em 0 .75em; font-weight:600; color:var(--ink); scroll-margin-top:84px }}
    .prose h3 {{ font-size:19px; line-height:1.38; margin:1.8em 0 .55em; font-weight:600; color:var(--ink); scroll-margin-top:84px }}
    .prose a {{ color:var(--accent); border-bottom:1px solid var(--link-line); transition:border-color .15s }}
    .prose a:hover {{ border-bottom-color:var(--accent) }}
    .prose strong {{ font-weight:600; color:var(--ink) }}
    .prose ul, .prose ol {{ padding-left:1.3em }}
    .prose li {{ margin:.45em 0; padding-left:.15em }}
    .prose li::marker {{ color:var(--ink-4) }}
    .prose hr {{ border:0; height:1px; background:var(--line); margin:2.4em 0 }}
    .prose blockquote {{ margin:1.6em 0; padding:4px 0 4px 18px; border-left:2px solid var(--ink); color:var(--ink) }}

    .meta-card {{ margin:0 0 2em; padding:16px 20px; border:1px solid var(--line); border-radius:var(--r); background:var(--paper); font-size:14.5px; line-height:1.75; color:var(--ink-2) }}
    .callout {{ margin:1.6em 0; padding:14px 18px; border-left:3px solid var(--accent); border-radius:0 8px 8px 0; background:var(--accent-soft); font-size:15.5px; line-height:1.75 }}
    .callout p {{ margin:0 }}

    /* tables */
    .prose .tw {{ overflow-x:auto; margin:1.8em 0; -webkit-overflow-scrolling:touch }}
    .prose table {{ width:100%; border-collapse:collapse; font-size:14px; line-height:1.55; font-variant-numeric:tabular-nums; text-align:left; margin:0 }}
    .prose th {{ font-size:12.5px; font-weight:600; color:var(--ink-2); vertical-align:bottom; padding:10px 14px 10px 0; border-bottom:1px solid var(--ink-2); white-space:nowrap }}
    .prose td {{ padding:10px 14px 10px 0; border-bottom:1px solid var(--line); vertical-align:top; color:var(--ink-2) }}
    .prose td:first-child {{ font-weight:600; color:var(--ink) }}
    .prose tr:last-child td {{ border-bottom:0 }}

    /* code */
    .prose code {{ font-family:var(--mono); font-size:.84em; background:var(--bg-2); padding:1px 5px; border-radius:4px; color:var(--ink) }}
    .prose pre {{ position:relative; background:var(--paper); border:1px solid var(--line); border-radius:8px; padding:16px 18px; overflow:auto; font-family:var(--mono); font-size:13px; line-height:1.6; color:var(--ink-2) }}
    .prose pre code {{ background:none; padding:0; font-size:inherit; color:inherit }}
    .prose pre.bib {{ font-size:12.5px }}
    .copy {{ position:absolute; top:8px; right:8px; font:500 12px/1 var(--sans); padding:6px 10px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--ink-3); cursor:pointer; opacity:.85; transition:opacity .15s }}
    .copy:hover {{ opacity:1; color:var(--ink) }}

    /* math */
    .prose .math {{ margin:1.6em 0; overflow-x:auto; overflow-y:hidden; padding:4px 0; text-align:center; color:var(--ink) }}
    .prose .katex {{ font-size:1.05em }}

    /* figures */
    .fig {{ counter-increment:fig; margin:2.4em 0; padding:0 }}
    .fig-img {{ padding:8px; border:1px solid var(--line); border-radius:var(--r); background:#FAF8F3 }}
    :root[data-theme="dark"] .fig-img {{ filter:brightness(.93) contrast(1.02) }}
    .fig-img img {{ width:100%; height:auto; border-radius:6px }}
    .fig figcaption {{ font-size:14px; line-height:1.6; color:var(--ink-3); padding-top:10px; text-align:left }}
    .fig figcaption::before {{ content:"图 " counter(fig) "　"; font-weight:600; color:var(--ink-2) }}

    /* footer */
    .foot {{ border-top:1px solid var(--line); margin-top:72px; padding:32px 0 48px; color:var(--ink-3); font-size:14px }}
    .foot .wrap {{ display:flex; flex-wrap:wrap; justify-content:space-between; gap:16px }}
    .foot nav {{ display:flex; gap:18px }}
    .foot a:hover {{ color:var(--ink) }}
  </style>
</head>
<body>
  <div class="progress" id="progress"></div>
  <header class="top" id="top">
    <div class="wrap">
      <a class="brand" href="https://blog.oppenheimer123.xyz/">
        <span class="brand-dot" aria-hidden="true"></span>
        <span>Feynman Sun</span>
      </a>
      <nav class="nav">
        <a href="https://blog.oppenheimer123.xyz/blog/" class="on">Writing</a>
        <a href="https://github.com/Feynman724">GitHub</a>
        <button class="icon-btn" id="themeBtn" type="button" title="Toggle light/dark theme" aria-label="Toggle theme">◐</button>
      </nav>
    </div>
  </header>

  <main>
    <div class="wrap post-wrap">
      <nav class="toc" aria-label="Table of contents">
        {toc_html}
      </nav>
      <div class="post-main">
        <header class="post-hero">
          <div class="crumb">
            <a href="https://blog.oppenheimer123.xyz/blog/">Writing</a>
            <span>/</span>
            <span>N1 AI School · Month 1 Lab</span>
          </div>
          <div class="post-top">
            <span class="date">2026-12-15 · 26 Pre-training Runs · 12 Figures</span>
            <div class="tags">
              <span class="tag">LLM Pre-training</span>
              <span class="tag">Scaling Law</span>
              <span class="tag">Muon</span>
              <span class="tag">Generalization</span>
            </div>
          </div>
          <h1>{title}</h1>
          <div class="byline">
            <span>Feynman Sun</span>
            <span class="dot-sep">·</span>
            <span>4× RTX 4090 (s115)</span>
            <span class="dot-sep">·</span>
            <span>~9.8B Total Tokens Processed</span>
          </div>
        </header>

        <article class="prose" lang="zh-CN">
          {article_html}
        </article>
      </div>
    </div>
  </main>

  <footer class="foot">
    <div class="wrap">
      <span>© 2026 Feynman Sun · Standalone preview styled for blog.oppenheimer123.xyz</span>
      <nav>
        <a href="https://blog.oppenheimer123.xyz/blog/">Writing</a>
        <a href="https://github.com/Feynman724">GitHub</a>
      </nav>
    </div>
  </footer>

  <script>
    const root = document.documentElement;
    const saved = localStorage.getItem('theme');
    if (saved) root.setAttribute('data-theme', saved);
    document.getElementById('themeBtn').addEventListener('click', () => {{
      const isDark = root.getAttribute('data-theme') === 'dark' ||
        (!root.getAttribute('data-theme') && matchMedia('(prefers-color-scheme:dark)').matches);
      const next = isDark ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      localStorage.setItem('theme', next);
    }});

    const topEl = document.getElementById('top');
    const prog = document.getElementById('progress');
    window.addEventListener('scroll', () => {{
      topEl.classList.toggle('scrolled', window.scrollY > 8);
      const max = document.documentElement.scrollHeight - window.innerHeight;
      prog.style.width = max > 0 ? `${{(window.scrollY / max) * 100}}%` : '0%';
    }}, {{ passive: true }});

    const tocLinks = [...document.querySelectorAll('.toc a')];
    const headings = tocLinks.map(a => document.getElementById(a.getAttribute('href').slice(1))).filter(Boolean);
    const io = new IntersectionObserver(entries => {{
      entries.forEach(e => {{
        if (e.isIntersecting) {{
          tocLinks.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id));
        }}
      }});
    }}, {{ rootMargin: '-84px 0px -70% 0px' }});
    headings.forEach(h => io.observe(h));

    document.querySelectorAll('.copy').forEach(btn => {{
      btn.addEventListener('click', async () => {{
        const code = btn.nextElementSibling?.textContent || '';
        try {{
          await navigator.clipboard.writeText(code);
          btn.textContent = 'Copied';
          setTimeout(() => btn.textContent = 'Copy', 1500);
        }} catch {{ btn.textContent = 'Failed'; }}
      }});
    }});
  </script>
</body>
</html>
"""


def main() -> None:
    raw_md = SOURCE_MD.read_text(encoding="utf-8")
    portable = make_portable_markdown(raw_md)
    PORTABLE_MD.parent.mkdir(parents=True, exist_ok=True)
    PORTABLE_MD.write_text(portable, encoding="utf-8")

    title, article_html, toc = markdown_to_html(portable)
    toc_html = "\n        ".join(
        f'<a href="#{hid}" class="l{lvl}">{html.escape(label)}</a>'
        for hid, label, lvl in toc
    )
    full_html = HTML_TEMPLATE.format(
        title=html.escape(title),
        toc_html=toc_html,
        article_html=article_html,
    )
    HTML_OUT.write_text(full_html, encoding="utf-8")

    # Self-verification checks
    img_srcs = re.findall(r'<img src="([^"]+)"', full_html)
    missing_imgs = [s for s in img_srcs if not (HTML_OUT.parent / s).exists()]
    raw_md_leaks = re.findall(r"(?<!<code>)\*\*[^<\n]+\*\*", article_html)
    raw_dollar_leaks = re.findall(r"\$\$", article_html)
    open_math = article_html.count("\\(")
    close_math = article_html.count("\\)")
    open_dmath = article_html.count("\\[")
    close_dmath = article_html.count("\\]")
    toc_ids = [hid for hid, _, _ in toc]
    missing_ids = [hid for hid in toc_ids if f'id="{hid}"' not in article_html]

    print(f"Portable Markdown: {PORTABLE_MD} ({len(portable):,} chars)")
    print(f"HTML Preview     : {HTML_OUT} ({len(full_html):,} chars)")
    print(f"Figures linked   : {len(img_srcs)} (missing: {len(missing_imgs)})")
    print(f"TOC entries      : {len(toc_ids)} (missing targets: {len(missing_ids)})")
    print(f"Inline math pairs: {open_math} / {close_math}")
    print(f"Display math pair: {open_dmath} / {close_dmath}")
    print(f"Raw ** leaks     : {len(raw_md_leaks)} | Raw $$ leaks: {len(raw_dollar_leaks)}")
    if missing_imgs or missing_ids or open_math != close_math or open_dmath != close_dmath or raw_md_leaks or raw_dollar_leaks:
        raise SystemExit("Verification FAILED!")
    print("ALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
