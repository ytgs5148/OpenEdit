"""Masks/effects/crop in the page: python3 tests/ui_fx.py <url> <out-prefix> video|photo   (dev-only: chromium + websockets)"""
import asyncio, base64, io, json, subprocess, sys, time, urllib.request
import numpy as np
import websockets
from PIL import Image
URL, OUT, KIND = sys.argv[1], sys.argv[2], sys.argv[3]
REC = {"masks": [{"type": "radial", "x": .45, "y": .4, "rx": .35, "ry": .22, "exposure": .7},
                 {"type": "radial", "x": .45, "y": .4, "rx": .4, "ry": .25, "invert": True, "exposure": -1.2},
                 {"type": "background", "saturation": -.8}],
       "crop": [.08, .1, .84, .8], "angle": 3, "clarity": .3, "glow": .3, "bg_blur": .4, "vignette": .4, "contrast": .2}


async def main():
    p = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                          "--ignore-gpu-blocklist", "--remote-debugging-port=9341", "--window-size=1300,800", "about:blank"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9341/json"))
                break
            except Exception:
                time.sleep(.25)
        ws = await websockets.connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_size=2**27)
        n, errs = 0, []

        async def cmd(m, **kw):
            nonlocal n
            n += 1
            i = n
            await ws.send(json.dumps({"id": i, "method": m, "params": kw}))
            while True:
                r = json.loads(await ws.recv())
                if r.get("method") in ("Runtime.exceptionThrown", "Runtime.consoleAPICalled"):
                    t = str(r["params"])[:300]
                    if "error" in t.lower():
                        errs.append(t)
                if r.get("id") == i:
                    return r.get("result", {})

        async def js(e):
            return (await cmd("Runtime.evaluate", expression=e, awaitPromise=True, returnByValue=True)).get("result", {}).get("value")

        async def until(e, sec=900):
            for _ in range(sec):
                if await js(e):
                    return True
                await asyncio.sleep(1)
            return False
        await cmd("Runtime.enable")
        await cmd("Page.navigate", url=URL)
        assert await until("typeof S!=='undefined'&&S&&" + ("VP.on&&VP.lutReady" if KIND == "video" else "$('#pic').naturalWidth>0"))
        await js(f"setRecipe({json.dumps(REC)},'t');document.querySelector('[data-t=adj]').click()")
        out = {}
        if KIND == "video":
            out["cutout_loaded"] = await until("!!VP.atlas")
            await js("cmp=false;applyCmp();VP.v.currentTime=VP.v.duration/2")
            await asyncio.sleep(3)
            gl_png = await js("(()=>{vdraw();return VP.cv.toDataURL('image/png')})()")
            still = await js("fetch('/api/render',{method:'POST',headers:H,body:JSON.stringify({id:S.id,recipe:R,frame:1})})"
                             ".then(r=>r.blob()).then(b=>new Promise(res=>{const f=new FileReader();f.onload=()=>res(f.result);f.readAsDataURL(b)}))")
            a = Image.open(io.BytesIO(base64.b64decode(gl_png.split(",")[1]))).convert("RGB")
            b = Image.open(io.BytesIO(base64.b64decode(still.split(",")[1]))).convert("RGB").resize(a.size, Image.Resampling.LANCZOS)
            out["canvas"], out["mean_diff_player_vs_server"] = a.size, round(float(np.abs(np.asarray(a, float) - np.asarray(b, float)).mean()), 1)
            c = Image.new("RGB", (a.width * 2 + 10, a.height))
            c.paste(a, (0, 0))
            c.paste(b, (a.width + 10, 0))
            c.save(OUT + "_cmp.jpg")
        else:
            await asyncio.sleep(12)
        await js("cmp=true;pos=.5;applyCmp()")
        await asyncio.sleep(2)
        out["chips"] = await js("[...document.querySelectorAll('#chips button')].map(b=>b.textContent)")
        out["wrap_vs_pic"] = await js("[$('#wrap').style.width,$('#wrap').style.height,$('#pic').naturalWidth,$('#pic').naturalHeight,$('#orig').naturalWidth,$('#orig').naturalHeight]")
        await js("document.querySelector('#chips button').click()")
        await asyncio.sleep(2)
        out["crop_removed"] = await js("!R.crop")
        await js(f"setRecipe({json.dumps(REC)},'t')")
        await asyncio.sleep(8)
        open(OUT + ".png", "wb").write(base64.b64decode((await cmd("Page.captureScreenshot", format="png"))["data"]))
        out["errors"] = errs[:3]
        print(json.dumps(out))
    finally:
        p.terminate()
asyncio.run(main())
