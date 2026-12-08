"""Write THIRD_PARTY_NOTICES.md as a UTF-8 HTML page (same text, unchanged,
inside <pre>). Static hosts serve .md without a charset, which garbles the
Chinese text in browsers.

Usage: python scripts/notices_html.py THIRD_PARTY_NOTICES.md _site/third-party-notices.html
"""

import html
import sys

src, dest = sys.argv[1], sys.argv[2]
with open(src, encoding="utf-8") as f:
    text = f.read()
page = (
    '<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
    "<title>moon_onnx third-party notices</title>\n"
    "<style>body{margin:0;padding:16px;font:14px/1.6 system-ui,sans-serif}"
    "pre{white-space:pre-wrap;word-break:break-word;max-width:980px;margin:0 auto}</style>\n"
    "</head>\n<body>\n<pre>" + html.escape(text) + "</pre>\n</body>\n</html>\n"
)
with open(dest, "w", encoding="utf-8", newline="\n") as f:
    f.write(page)
