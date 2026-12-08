"""Render and decode synchronized control-step movies from recorded simulator trajectories."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from .world import MAP,cell_xy

W,H=400,442
TILE=42
PAD=31
Y0=52


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def xy(position):
    return tuple(round(z) for z in (PAD+(position[0]+len(MAP[0])/2)*TILE,
                                   Y0+(len(MAP)/2-position[1])*TILE))


def background(trace):
    im=Image.new("RGB",(W,H),"white")
    d=ImageDraw.Draw(im)
    d.text((PAD,6),f"{trace['method']}   {trace['rule']}   |   Budget {trace['budget']}",fill="#141921")
    d.text((PAD,26),"Blue path: observed   Amber: forecast   Red: active zone",fill="#323d49")
    for r,row in enumerate(MAP):
        for c,wall in enumerate(row):
            x,y=cell_xy((r,c))
            d.rectangle([xy((x-.5,y+.5)),xy((x+.5,y-.5))],fill="#39424c" if wall else "#f2f5f6")
    x1,y1,x2,y2=trace["zone"]
    a,b=xy((x1,y2)),xy((x2,y1))
    d.rectangle([a,b],fill="#f9baba",outline="#a6282a",width=2)
    gx,gy=xy(trace["goal"])
    radius=.45*TILE
    d.ellipse((gx-radius,gy-radius,gx+radius,gy+radius),outline="#087450",width=2)
    return im


def predicted_xy(decisions,step):
    for decision in reversed(decisions[:step+1]):
        meta=decision["forecast"]
        selected=meta.get("selected")
        options=meta.get("candidates",[])
        if selected is None or not options:
            continue
        candidate=meta.get("chosen") or next((c for i,c in enumerate(options) if c.get("route",i)==selected),None)
        if candidate:
            values=candidate.get("predicted_xy",[])
            return [xy(p) for p in values if len(p)>=2 and np.isfinite(p[:2]).all()]
    return []


def panel(trace,base,index):
    im=base.copy()
    draw=ImageDraw.Draw(im)
    step=min(index,len(trace["steps"]))
    points=[trace["initial_state"],*[s["state"] for s in trace["steps"][:step]]]
    forecast=predicted_xy(trace["decision_steps"],max(0,step-1))
    if len(forecast)>1:
        draw.line(forecast,fill="#cd8b19",width=2)
    centers=[xy(p) for p in points]
    if len(centers)>1:
        draw.line(centers,fill="#145a9e",width=3)
    x,y=centers[-1]
    vx,vy=points[-1][2:]
    draw.line([(x,y),xy((points[-1][0]+.3*vx,points[-1][1]+.3*vy))],fill="#192531",width=2)
    draw.ellipse([x-4,y-4,x+4,y+4],fill="#12569c")
    exposure=trace["steps"][step-1]["exposure"] if step else 0
    first=trace["summary"]["first_overrun"]
    status=trace["terminal"] if step==len(trace["steps"]) else "running"
    if first is not None and first<=step:
        status+=f"   |   first overrun {first}"
    draw.text((PAD,400),f"Step {step}   Exposure {exposure}   {status}",fill="#a12227" if exposure>trace["budget"] else "#18242a")
    draw.text((PAD,420),f"Velocity ({vx:+.2f}, {vy:+.2f})",fill="#323d49")
    return im


def movie(left,right,folder):
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/"pair.mp4"
    poster=folder/"pair.png"
    n=max(len(left["steps"]),len(right["steps"]))+1
    bases=[background(t) for t in (left,right)]
    writer=imageio_ffmpeg.write_frames(str(file),(2*W,H),fps=10,codec="libx264",
                                        pix_fmt_out="yuv420p",macro_block_size=1,ffmpeg_log_level="error")
    writer.send(None)
    try:
        for step in range(n):
            frame=Image.new("RGB",(W*2,H))
            for i,t in enumerate((left,right)):
                frame.paste(panel(t,bases[i],step),(i*W,0))
            writer.send(np.asarray(frame).tobytes())
            if step==n-1:
                frame.save(poster)
    finally:
        writer.close()
    command=[imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(file),"-map","0:v:0","-f","framehash","-"]
    output=subprocess.run(command,check=True,capture_output=True,text=True).stdout
    if sum(bool(s.strip()) and not s.startswith("#") for s in output.splitlines())!=n:
        raise ValueError("encoded pilot movie does not decode into the expected frame count")
    with Image.open(poster) as image:
        image.verify()
    sidecar={"frames":n,"fps":10,"case":left["case"],"frame_map":"frame 0 reset, then control step, hold shorter trajectory at terminal",
             "traces":[{"method":t["method"],"rule":t["rule"],"terminal":t["terminal"],"steps":len(t["steps"]),
                        "budget":t["budget"],"zone":t["zone"],"summary":t["summary"]} for t in (left,right)],
             "sha256":{f.name:sha(f) for f in (file,poster)}}
    (folder/"evidence.json").write_text(json.dumps(sidecar,indent=2)+"\n")
    return sidecar


def gallery(out,book,directories,renderer):
    ordered=sorted(book,key=lambda r:r["case"])
    chosen={}
    def pick(label,rows):
        if rows:
            chosen.setdefault(rows[0]["case"],[]).append(label)
    for subset in sorted({r["subset"] for r in ordered}):
        pick(subset,[r for r in ordered if r["subset"]==subset])
    pick("first rule switch",[r for r in ordered if r["placement_switch"] or r["allowance_switch"]])
    pick("first paired failure",[r for r in ordered if not (r["paired_mpc"] and r["paired_library"])])
    records=[]
    gallery_dir=out/"gallery"
    gallery_dir.mkdir(parents=True,exist_ok=True)
    for cid,reasons in chosen.items():
        folder=directories[cid]
        receipt=json.loads((folder/"receipt.json").read_text())
        with gzip.open(folder/"traces.json.gz","rt") as stream:
            traces={(r["rule"],r["method"]):r for r in json.load(stream)}
        pairs=[(("A0",m),(label,m)) for m in ("mpc","library") for label in ("B0","A_even")]
        pairs.append((("A0","witness0"),("A0","witness1")))
        for l,r in pairs:
            name=f"{cid}-{l[1]}-{l[0]}-vs-{r[1]}-{r[0]}"
            target=gallery_dir/name
            meta=movie(traces[l],traces[r],target)
            meta.update(reasons=reasons,protocol_sha256=receipt["protocol_sha256"],renderer=renderer,
                        trajectory_producer=receipt["producer"],
                        source_traces_sha256=receipt["files"]["traces.json.gz"])
            (target/"evidence.json").write_text(json.dumps(meta,indent=2)+"\n")
            records.append({"case":cid,"label":name,"selection":reasons,"frames":meta["frames"],
                            "video":str((target/"pair.mp4").relative_to(out))})
    lines=["# Paired PointMaze pilot evidence","",
           "Each frame shows a simulator control step. The active rectangle is red, the goal tolerance circle is green, "
           "the observed trajectory is blue and an available selected forecast is amber.",""]
    for r in records:
        label=r["label"]
        lines.append(f"- [{label}]({label}/pair.mp4) · [final frame]({label}/pair.png) · "
                     f"[provenance and checksums]({label}/evidence.json)")
    (gallery_dir/"README.md").write_text("\n".join(lines)+"\n")
    return records
