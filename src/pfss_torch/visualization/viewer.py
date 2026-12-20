"""Offline interactive projection of traced 3D paths. No web dependencies."""

import json
from pathlib import Path

import numpy as np

from .topology import _camera, _paths


def write_html(lines, path, longitude, latitude, overwrite):
    _camera(longitude, latitude)
    data = []
    for xyz, key in _paths(lines):
        # Only the display copy is thinned. Keep both endpoints.
        skip = max(1, len(xyz)//220)
        poly = np.vstack([xyz[:-1:skip], xyz[-1:]])
        data.append([key, poly.round(5).ravel().tolist()])
    br = lines.magnetogram
    scale = np.percentile(abs(br), 90) or 1.
    pixels = np.rint(np.clip(br / scale, -1, 1)*127).astype(np.int8)
    payload = dict(linear=lines.latitude_grid=="linear", paths=data, limits=[float(longitude), float(latitude)],
                   rss=lines.rss, lon0=lines.lon0, skipped=len(lines)-len(data),
                   magnetogram=pixels.tolist())
    text = _HTML.replace("DATA_HERE", json.dumps(payload, allow_nan=False, separators=(",", ":")))
    with Path(path).open("w" if overwrite else "x", encoding="utf8") as out:
        out.write(text)


_HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PFSS-Torch · Coronal field lines</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#081729;color:#ecf4fa;font:15px/1.5 system-ui,sans-serif}
main{max-width:1190px;margin:auto;display:grid;grid-template-columns:1fr 265px;align-items:center;padding:2vw}
canvas{display:block;width:100%;touch-action:none;cursor:grab;outline-offset:1px}canvas:active{cursor:grabbing}
aside{padding:16px}small{letter-spacing:.12em;color:#8edace}h1{line-height:1.1;font-weight:550;font-size:32px;margin:12px 0}
p{color:#b2c6d9}label{display:block;padding:6px 0;cursor:pointer}input{accent-color:#7ce1cc;vertical-align:middle}
button{background:#18334c;color:#efffff;padding:8px 15px;border:1px solid #466480;border-radius:6px;cursor:pointer}
output{font-size:13px;color:#c4dbea;display:block;margin:18px 0;font-variant-numeric:tabular-nums}
@media(max-width:740px){main{display:block}aside{padding:10px 22px}h1{font-size:24px}label{display:inline-block;margin-right:10px}}
</style><main><canvas tabindex="0" width="1200" height="1200" aria-label="Magnetic paths. Drag or use arrow keys to rotate."></canvas>
<aside><small>PFSS-TORCH / 3D</small><h1>Coronal field lines</h1><p id="summary"></p>
<label style="color:#ff9574"><input type="checkbox" checked value="1"> Open positive</label>
<label style="color:#63ddfa"><input type="checkbox" checked value="-1"> Open negative</label>
<label style="color:#ffe9b2"><input type="checkbox" checked value="0"> Closed</label>
<output></output><button>Reset view</button><p>Drag the Sun or use the arrow keys to rotate. The dashed circle outlines the source surface.</p>
</aside></main><script>
const data=DATA_HERE;
const canvas=document.querySelector("canvas"),ctx=canvas.getContext("2d"),keys=document.querySelectorAll("input");
const colors={"1":"#ff805e","-1":"#54dafa","0":"#ffe9b2"};
const rad=Math.PI/180, S=575/data.rss, N=430, tex=document.createElement("canvas");
tex.width=tex.height=N;
const tx=tex.getContext("2d"), img=tx.createImageData(N,N), br=data.magnetogram;
let [lon,lat]=data.limits, drag=null, pending=false;
document.querySelector("#summary").textContent=data.paths.length+" paths · "+data.rss+" R☉"+(data.skipped?" · "+data.skipped+" omitted":"");
function draw(){
 pending=false;lon=(lon%360+360)%360;lat=Math.min(90,Math.max(-90,lat));
 const c=Math.cos(lon*rad),s=Math.sin(lon*rad),C=Math.cos(lat*rad),B=Math.sin(lat*rad);
 document.querySelector("output").textContent="View   "+lon.toFixed(1)+"° longitude, "+lat.toFixed(1)+"° latitude";
 ctx.setTransform(1,0,0,1,600,600);ctx.clearRect(-600,-600,1200,1200);
 ctx.beginPath();ctx.arc(0,0,575,0,2*Math.PI);ctx.fillStyle="#0b2036";ctx.fill();
 ctx.strokeStyle="#58778f";ctx.setLineDash([5,7]);ctx.stroke();ctx.setLineDash([]);
 const groups=Array.from({length:2},()=>({"1":new Path2D(),"-1":new Path2D(),"0":new Path2D()}));
 for(const [key,p] of data.paths){
  let X,Y;
  for(let i=0;i<p.length;i+=3){
   const x=p[i],y=p[i+1],z=p[i+2],a=x*c+y*s,u=(y*c-x*s)*S,v=(B*a-C*z)*S;
   const group=groups[Number(C*a+B*z>=0)][key];
   if(i){group.moveTo(X,Y);group.lineTo(u,v)}
   X=u;Y=v;
  }
 }
 function layer(f){
  ctx.lineCap="round";
  for(const input of keys){
   if(!input.checked)continue;
   ctx.strokeStyle=colors[input.value];ctx.lineWidth=input.value==="0"?1.25:1.85;
   ctx.globalAlpha=f ? .86 : .43;ctx.stroke(groups[f][input.value]);
  }
  ctx.globalAlpha=1;
 }
 layer(0);
 for(let j=0;j<N;j++)for(let i=0;i<N;i++){
  const x=(i+.5)*2/N-1,y=1-(j+.5)*2/N,q=1-x*x-y*y;
  if(q<0)continue;
  const z=Math.sqrt(q),a=C*z-B*y,w=C*y+B*z,u=(Math.atan2(x,a)/rad+lon-data.lon0+720)%360;
  const tlat=data.linear?Math.asin(Math.max(-1,Math.min(1,w)))*2/Math.PI:w;
  const row=br[Math.min(br.length-1,Math.max(0,Math.floor((tlat+1)*br.length/2)))];
  const b=row[Math.floor(u*row.length/360)]/127,t=Math.abs(b),l=.47+.48*z+.12*y-.06*x,k=(j*N+i)*4;
  img.data[k]=l*(112+t*(b>0?143:-86));img.data[k+1]=l*(128-t*14);
  img.data[k+2]=l*(148+t*(b>0?-77:71));img.data[k+3]=255;
 }
 tx.putImageData(img,0,0);ctx.drawImage(tex,-S,-S,2*S,2*S);layer(1);
}
function paint(){if(!pending){pending=true;requestAnimationFrame(draw)}}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,lon,lat]};
canvas.onpointermove=e=>{if(drag){const k=200/canvas.clientWidth;lon=drag[2]-(e.clientX-drag[0])*k;lat=drag[3]+(e.clientY-drag[1])*k;paint()}};
canvas.onlostpointercapture=()=>{drag=null};
canvas.onkeydown=e=>{const d={ArrowLeft:[-5,0],ArrowRight:[5,0],ArrowUp:[0,5],ArrowDown:[0,-5]}[e.key];
 if(d){e.preventDefault();lon+=d[0];lat+=d[1];paint()}};
document.querySelector("button").onclick=()=>{[lon,lat]=data.limits;keys.forEach(k=>k.checked=true);paint()};
keys.forEach(k=>k.onchange=paint);draw();
</script></html>"""
