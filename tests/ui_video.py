"""Check video playback + live grade: python3 tests/ui_video.py <url-with-token> <out.png>   (dev-only: chromium + websockets)"""
import asyncio, base64, json, subprocess, sys, time, urllib.request
import websockets
URL, OUT = sys.argv[1], sys.argv[2]
async def main():
    p = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
                          "--autoplay-policy=no-user-gesture-required", "--remote-debugging-port=9336", "--window-size=1300,800", "about:blank"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try: tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9336/json")); break
            except Exception: time.sleep(.25)
        ws = await websockets.connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_size=2**26)
        n = 0; errs = []
        async def cmd(m, **kw):
            nonlocal n; n += 1; i = n
            await ws.send(json.dumps({"id": i, "method": m, "params": kw}))
            while True:
                r = json.loads(await ws.recv())
                if r.get("method") == "Runtime.exceptionThrown": errs.append(str(r["params"]["exceptionDetails"])[:300])
                if r.get("id") == i: return r.get("result", {})
        async def js(e): return (await cmd("Runtime.evaluate", expression=e, awaitPromise=True, returnByValue=True)).get("result", {}).get("value")
        await cmd("Runtime.enable"); await cmd("Page.navigate", url=URL)
        for _ in range(90):
            await asyncio.sleep(1)
            if await js("typeof VP!=='undefined'&&VP.on&&VP.lutReady"): break
        out = {"player_on": await js("VP.on"), "prep_msg": await js("document.querySelector('#vprep')?.textContent||null")}
        if out["player_on"]:
            await js("VP.v.muted=true;document.querySelector('#vplay').click()"); await asyncio.sleep(3)
            out["playing"] = await js("!VP.v.paused"); out["t"] = round(await js("VP.v.currentTime"), 2); out["video_px"] = await js("[VP.v.videoWidth,VP.v.videoHeight]")
            px = "(()=>{vdraw();const gl=VP.gl,w=VP.cv.width,h=VP.cv.height,b=new Uint8Array(4);gl.readPixels(w>>1,h>>1,1,1,gl.RGBA,gl.UNSIGNED_BYTE,b);return [...b]})()"
            await js("cmp=false;applyCmp()"); out["neutral_px"] = await js(px)
            await js("setRecipe({contrast:.5,saturation:.6,temp:.4,exposure:.6,shadow_amt:.6,shadow_hue:220},'t')"); await asyncio.sleep(2.5)
            out["graded_px"] = await js(px)
            await js("cmp=true;pos=.4;applyCmp()"); await asyncio.sleep(.5)
            out["css_hnd"] = await js("$('#wrap').style.getPropertyValue('--x')")
            open(OUT, "wb").write(base64.b64decode((await cmd("Page.captureScreenshot", format="png"))["data"]))
        out["js_errors"] = errs; print(json.dumps(out, indent=1))
    finally: p.terminate()
asyncio.run(main())
