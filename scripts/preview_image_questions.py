"""Build an offline contact sheet of exact TextProd input bytes."""
from base64 import b64encode
from html import escape
import json
from scripts.build_image_questions import ROOT,TASKS,PROMPTS
from src.tools.image_gen import render

def preview():
    html = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Summertalk · Image classification</title>
<style>
body{background:#111720;color:#eef3ff;max-width:1080px;margin:auto;padding:3vw;font:16px system-ui}
h1{font-size:clamp(25px,4vw,40px);margin:8px 0}p,small{color:#b5c7dc}small{letter-spacing:.15em}
h2{margin-top:42px;font-size:21px}strong{color:#71e1c1;margin-right:12px}
article{display:flex;gap:18px;align-items:center;border-top:1px solid #314050;padding:10px 0}
b{width:110px}section{display:flex;flex-wrap:wrap;gap:6px;flex:1}
img{width:clamp(32px,6vw,68px);image-rendering:pixelated;border:1px solid #455668;border-radius:3px}
section:last-child img{border-color:#71e1c1}
</style><small>SUMMERTALK &nbsp; / &nbsp; VISION 01</small><h1>What the model sees</h1>
<p>Each tile shows eight bytes at pixel scale. Five TextProd examples on the left,
five held-out examples in green on the right. Hover for hexadecimal row values.</p>''']
    panels = [json.loads((ROOT/"data"/file).read_text())["questions"]
              for file in ("vision/pilot.json","benchmarks/image_v1.json")]
    for level, prompt in enumerate(PROMPTS,1):
        html.append(f'<h2><strong>0{level}</strong>{escape(prompt)}</h2>')
        for label in sorted({q["answer"] for q in panels[0] if q["image_level"]==level}):
            html.append(f'<article><b>{escape(label)}</b>')
            for rows in panels:
                html.append('<section>')
                for q in rows:
                    if q["answer"]!=label or q["image_level"]!=level:
                        continue
                    frame = bytes(q["image"])
                    png = b64encode(render(frame)).decode()
                    html.append(f'<img alt="{escape(label)}" title="{frame.hex(" ")}" src="data:image/png;base64,{png}">')
                html.append('</section>')
            html.append('</article>')
    html.append('</html>')
    path=ROOT/"data/previews/image_v1.html"
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(''.join(html))
    return path

if __name__ == "__main__":
    print(preview())
