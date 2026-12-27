"""Build offline versioned HTML with '.[solar,dev]' and tools/gallery.py output."""
import argparse
import base64
from html import escape
from pathlib import Path
import re
from urllib.parse import urlsplit

from latex2mathml.converter import convert
from readme_renderer.markdown import render

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT/"src/pfss_torch/_version.py").read_text().split('"')[1]
REPO = "https://github.com/PrateekMayank/PFSS-Torch"
TREE = f"{REPO}/blob/v{VERSION}/"
PAGES = {
    "quickstart": ("Quick start", "README.md"),
    "adapt": ("Native ADAPT maps", "docs/adapt.md"),
    "magnetograms": ("Magnetograms", "docs/magnetograms.md"),
    "shapes": ("Source surface shape", "docs/shapes.md"),
    "products": ("Field products", "docs/products.md"),
    "topology": ("Field lines", "docs/topology.md"),
    "sensitivity": ("Sensitivity & fitting", "docs/sensitivity.md"),
    "controls": ("Tensor controls", "docs/controls.md"),
    "formulation": ("Mathematics", "docs/formulation.md"),
    "validation": ("Validation", "docs/validation.md"),
    "verification": ("Testing", "docs/verification.md"),
    "reproduction": ("Reproducibility", "docs/reproduction.md"),
    "design": ("Design record", "docs/design.md"),
    "citation": ("Citation", "CITATION.cff"),
    "changes": ("Changes", "CHANGELOG.md"),
    "contributing": ("Contribute", "CONTRIBUTING.md"),
    "security": ("Security", "SECURITY.md"),
    "license": ("License", "LICENSE"),
    "notice": ("Attribution", "NOTICE"),
    "original": ("Original license", "LICENSE.pfsspy"),
}
for path in sorted((ROOT/"examples").glob("*.py")):
    PAGES["example-"+path.stem] = (path.name, "examples/"+path.name)


def inline(path):
    mime = {".png": "image/png", ".svg": "image/svg+xml"}[path.suffix]
    return "data:"+mime+";base64,"+base64.b64encode(path.read_bytes()).decode()


def article(file):
    path = ROOT/file
    text = path.read_text()
    if path.suffix != ".md":
        label = "Software citation" if file == "CITATION.cff" else path.name
        return f"<h1>{label}</h1><pre><code>{escape(text)}</code></pre>"
    maths = []

    def math(match):
        block = match[1] == "$$"
        xml = convert(match[2].strip(), display="block" if block else "inline")
        maths.append('<div class="equation">'+xml+'</div>' if block else xml)
        return "FORMULA"+str(len(maths)-1)+"END"

    if path.stem in ("controls", "formulation"):
        text = re.sub(r"(\${1,2})(.+?)\1", math, text, flags=re.S)
    body = render(text)
    if not body:
        raise RuntimeError("Install the development extra to render Markdown")
    for i, xml in enumerate(maths):
        body = body.replace("FORMULA"+str(i)+"END", xml)

    def resolve(match):
        key, url = match.groups()
        if urlsplit(url).scheme or url.startswith("#"):
            return match[0]
        target = (path.parent/urlsplit(url).path).resolve()
        if not target.exists():
            raise FileNotFoundError(target)
        if key == "src":
            new = inline(target)
        else:
            rel = str(target.relative_to(ROOT))
            new = "#quickstart" if rel == "docs/README.md" else next(("#"+slug for slug, (_, p) in PAGES.items() if p == rel), TREE+rel)
        return f'{key}="{new}"'

    body = re.sub(r'(href|src)="([^"]+)"', resolve, body)
    return body.replace("<table>", '<div class="scroll"><table>').replace("</table>","</table></div>")


def build(art):
    field = (art/"field.html").read_text()
    field = field.replace("</style>", """main{display:block;padding:0}aside{display:none}
    body{background:transparent;overflow:hidden}canvas{outline-offset:-6px}</style>""")
    sidebar = []
    pages = []
    for slug, (label, file) in PAGES.items():
        sidebar.append(f'<a href="#{slug}">{escape(label)}</a>')
        pages.append(f'<article id="{slug}" hidden>{article(file)}</article>')
    return (HTML.replace("@@VERSION", VERSION).replace("@@MARK",inline(ROOT/"docs/assets/pfss-torch.svg"))
            .replace("@@REPO",REPO).replace("@@FIELD",escape(field, quote=True))
            .replace("@@SIDEBAR","".join(sidebar)).replace("@@PAGES","".join(pages)))


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PFSS-Torch · Differentiable coronal magnetic fields</title>
<style>
*{box-sizing:border-box}body{margin:0;font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#133148;background:#f7f9fa}
a{color:#006f71;text-underline-offset:3px}button,input,select{font:inherit}button{cursor:pointer}button:focus-visible,a:focus-visible{outline:3px solid #ed9d42}
h1,h2,h3{line-height:1.17;letter-spacing:-.015em}h1{font-size:clamp(29px,4vw,45px);font-weight:630}h2{font-size:28px;font-weight:610;margin:1.6em 0 .6em}
header{background:#081a2b;border-bottom:1px solid #264055;color:white}nav,.hero,.wrap{width:min(1160px,91%);margin:auto}
nav{display:flex;align-items:center;gap:26px;min-height:72px}nav a{color:#e8f1f7;text-decoration:none;font-size:14px}
nav .brand{margin-right:auto;display:flex;align-items:center;font-size:22px;font-weight:620;letter-spacing:-.65px}
nav img{width:32px;margin-right:10px}nav span{font-size:12px;color:#9ed7d1;letter-spacing:.03em;font-weight:500;margin-left:12px}
#home{background:radial-gradient(circle at 74% 50%,#12344c,#081a2b 49%);color:white}
.hero{display:grid;grid-template-columns:1fr .94fr;align-items:center;gap:28px;padding:34px 0 40px}
.hero h1{font-size:clamp(52px,6.8vw,90px);line-height:1;letter-spacing:-.027em;margin:20px 0}
.eyebrow{font-size:12px;text-transform:uppercase;letter-spacing:.155em;font-weight:650;color:#71d9cc}
.lead{font-size:clamp(21px,2vw,27px);max-width:19em;text-wrap:balance;letter-spacing:-.015em;line-height:1.26;margin:0 0 18px}
.description{color:#bcd1df;font-size:17px;max-width:480px;margin-bottom:26px}
.actions{display:flex;flex-wrap:wrap;gap:12px}.actions a,.copy{font-weight:570;text-decoration:none;border:1px solid #49657a;border-radius:7px;padding:10px 18px;color:#e0ebfa;font-size:15px}
.actions a:first-child{background:#77e1ce;border-color:#77e1ce;color:#052a30}.actions a:hover{filter:brightness(1.13)}
.install{background:#0b2336;color:#d2edf2;display:flex;align-items:center;border-radius:7px;max-width:480px;border:1px solid #2d4b63;justify-content:space-between;padding:10px 13px;margin:25px 0 13px}
.install code{background:none;color:inherit;font-size:14px}.copy{background:none;color:#96e0da;padding:3px 9px;font-size:12px}
.sub{font-size:13px;color:#9cb7c9}
figure{margin:0;text-align:center}.globe{width:min(100%,480px);aspect-ratio:1;border:0;display:block;margin:0 auto}
.legend{display:flex;justify-content:center;gap:18px;font-size:12px;color:#cbdae8}.legend i{width:16px;height:2px;display:inline-block;margin:0 5px 4px 0}
figcaption{font-size:13px;color:#aac6d6;margin-top:10px}
.wrap{padding:42px 0 54px}.wrap h2{margin-top:0}
.links{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}
.links a{padding:19px 0;border-top:2px solid #189889;text-decoration:none;color:#123450}
.links strong{font-size:20px;letter-spacing:-.03em}.links p{color:#445c6b;line-height:1.5;margin:9px 0}
footer{color:#4c6674;font-size:13px;padding:22px 4%;border-top:1px solid #d6e5ea;text-align:center}
#docs{width:min(1160px,95%);margin:auto;display:grid;grid-template-columns:215px minmax(0,1fr);gap:24px;padding:30px 0}
[hidden]{display:none!important}aside{height:calc(100vh - 120px);overflow-y:auto;position:sticky;top:18px}
aside a{display:block;padding:6px 10px;color:#305168;font-size:14px;text-decoration:none;border-radius:5px}
aside a:hover,aside a.current{background:#dcefeb;color:#005b53}
article{min-width:0;background:white;padding:clamp(14px,4vw,45px);border:1px solid #dce6ee;border-radius:10px;overflow-wrap:anywhere}
article :first-child{margin-top:0}article img{max-width:100%;height:auto}article img[alt="PFSS-Torch"]{width:270px}
code,pre{font:14px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace}code{color:#18556b;background:#edf4f5;padding:2px 4px;border-radius:4px}
pre{background:#0b2236;color:#def7fa;padding:16px 21px;border-radius:7px;overflow:auto}pre code{color:inherit;padding:0;background:none}
table{width:100%;border-collapse:collapse}td,th{border-bottom:1px solid #d9e6ea;padding:8px;text-align:left;font-size:14px}
th{background:#edf5f6}.scroll,.equation{max-width:100%;overflow:auto}.equation{padding:12px 0}math{font-size:1.06em}
#picker{display:none}
@media(max-width:800px){.hero,.links,#docs{grid-template-columns:1fr}.globe{width:min(100%,430px)}.hero{padding-top:43px}.description{font-size:16px}nav{gap:13px;min-height:61px}nav a{font-size:13px}nav span,nav .extra,aside{display:none}nav .brand{font-size:18px}nav img{width:25px;margin-right:6px}.legend{gap:9px}.install code{font-size:12px}.install{gap:10px;padding:8px}.actions a{font-size:14px;padding:10px 12px}#picker{display:block;width:100%;max-width:100%;padding:9px}#docs{padding-top:14px;gap:14px}.links{gap:0}}
</style></head>
<body>
<header><nav><a class="brand" href="#start"><img alt="" src="@@MARK">PFSS-Torch<span>v@@VERSION</span></a>
<a href="#quickstart">Guides</a><a href="#validation">Validation</a><a class="extra" href="#citation">Cite</a><a class="extra" href="@@REPO">GitHub ↗</a></nav></header>
<main id="home"><div class="hero">
<div><div class="eyebrow">Computational heliophysics</div>
<h1>PFSS-Torch</h1><p class="lead">Differentiable coronal magnetic field extrapolation in PyTorch</p>
<p class="description">Trace the magnetic field from the photosphere into the corona. Measure how a change in the magnetogram or source-surface radius affects the field and the open flux reaching the heliosphere.</p>
<div class="actions"><a href="#quickstart">Get started →</a><a href="#sensitivity">Explore sensitivities</a></div>
<div class="install"><code>pip install "pfss-torch[solar]"</code><button class="copy" type="button">Copy</button></div>
<div class="sub">Python 3.10+ &nbsp; · &nbsp; Offline example included &nbsp; · &nbsp; GPLv3</div></div>
<figure><iframe title="Rotatable synthetic magnetic field" class="globe" srcdoc="@@FIELD"></iframe>
<div class="legend"><span><i style="background:#ff805e"></i>Open positive</span><span><i style="background:#54dafa"></i>Open negative</span><span><i style="background:#ffe9b2"></i>Closed</span></div>
<figcaption>Synthetic field · Source surface at 2.5 R☉ · Drag to rotate</figcaption></figure>
</div></main>
<section class="wrap" id="discover"><h2>From a magnetogram to a measurement</h2><div class="links">
<a href="#magnetograms"><strong>Prepare a map ↗</strong><p>Read a GONG or ADAPT map, check its orientation and make a controlled change to the input field.</p></a>
<a href="#topology"><strong>Follow field lines ↗</strong><p>Locate open and closed paths and measure the expansion of magnetic flux tubes.</p></a>
<a href="#validation"><strong>Check the solver ↗</strong><p>Inspect the 60-map comparison with pfsspy and the tests of field gradients and fitted radii.</p></a>
</div></section>
<section id="docs" hidden><aside>@@SIDEBAR</aside><select id="picker" aria-label="Guide"></select>@@PAGES</section>
<footer>PFSS-Torch @@VERSION &nbsp; · &nbsp; <a href="#citation">Citation</a> &nbsp; · &nbsp; <a href="#license">License</a> &nbsp; · &nbsp; <a href="#notice">Attribution</a> &nbsp; · &nbsp; <a href="#security">Security</a></footer>
<script>
const select=document.querySelector('#picker'),links=document.querySelectorAll('aside a');
links.forEach(a=>select.add(new Option(a.textContent,a.hash.slice(1))));
select.onchange=()=>location.hash=select.value;
function route(){
 const key=location.hash.slice(1), target=document.getElementById(key), isDoc=target&&target.tagName==='ARTICLE';
 document.querySelector('#home').hidden=!!isDoc;
 document.querySelector('#discover').hidden=!!isDoc;
 document.querySelector('#docs').hidden=!isDoc;
 document.querySelectorAll('article').forEach(a=>a.hidden=a.id!==key);
 links.forEach(a=>a.classList.toggle('current',a.hash===location.hash));
 if(isDoc)select.value=key;
 window.scrollTo(0,0);
}
window.addEventListener('hashchange',route);route();
document.querySelector('.copy').onclick=async e=>{
 const button=e.currentTarget, code=button.previousElementSibling;
 try {await navigator.clipboard.writeText(code.textContent);button.textContent='Copied'}
 catch {const r=document.createRange();r.selectNodeContents(code);const s=getSelection();s.removeAllRanges();s.addRange(r);button.textContent='Selected'}
 setTimeout(()=>button.textContent='Copy',1800)
};
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("art", type=Path, help="Output from tools/gallery.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build(args.art), encoding="utf8")
