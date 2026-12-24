import sys, markdown
src = open(sys.argv[1], encoding="utf-8").read()

import re
src = re.sub(r"(?m)^((?:  )+)(?=\S)", lambda m: m.group(1)*2, src)
src = re.sub(r"(?m)^ +(\|)", r"\1", src)
src = re.sub(r"(?m)^([^|\n].*)\n\n?(\|)", r"\1\n\n\2", src)
src = re.sub(r"(?m)^((?!\s*- )(?!\s*$).+)\n(\s*- )", r"\1\n\n\2", src)
body = markdown.markdown(src, extensions=["tables"])
css = """
@page { size: A4; margin: 16mm 15mm; }
body { font-family: -apple-system, Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1a1a1a; }
h2 { break-after: avoid; page-break-after: avoid; font-size: 14pt; border-bottom: 1.5px solid #444; padding-bottom: 3px; margin-top: 22px; }
h3 { font-size: 11.5pt; margin: 16px 0 4px; color: #123; break-after: avoid; }
p { margin: 5px 0; } ul { margin: 4px 0 6px; padding-left: 20px; } li { margin: 2px 0; }
code { font-family: Menlo, monospace; font-size: 9pt; background: #f2f2f2; padding: 0 3px; border-radius: 3px; }
img { max-width: 100%; display: block; margin: 8px auto; break-inside: avoid; } h1 { font-size: 18pt; margin: 0 0 4px; } table { border-collapse: collapse; margin: 6px 0 8px; font-size: 9.5pt; break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3px 7px; text-align: left; vertical-align: top; }
th { background: #eee; }
hr { border: 0; border-top: 1px solid #ddd; margin: 14px 0; }
"""
open(sys.argv[2], "w", encoding="utf-8").write(
    f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>")
