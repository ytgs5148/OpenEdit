"""Check the before/after slider: python3 tests/ui_compare.py <url-with-token> <out.png>   (dev-only: chromium + websockets)"""
import asyncio, base64, json, subprocess, sys, time, urllib.request
import websockets
URL, OUT = sys.argv[1], sys.argv[2]
async def main():
    p = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=9335", "--window-size=1300,800", "about:blank"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try: tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9335/json")); break
            except Exception: time.sleep(.25)
        ws = await websockets.connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_size=2**26)
        n = 0; errs = []
        async def cmd(m, **kw):
            nonlocal n; n += 1; i = n
            await ws.send(json.dumps({"id": i, "method": m, "params": kw}))
            while True:
                r = json.loads(await ws.recv())
                if r.get("method") == "Runtime.exceptionThrown": errs.append(str(r["params"]["exceptionDetails"]))
                if r.get("id") == i: return r.get("result", {})
        async def js(e): return (await cmd("Runtime.evaluate", expression=e, awaitPromise=True, returnByValue=True)).get("result", {}).get("value")
        await cmd("Runtime.enable"); await cmd("Page.navigate", url=URL); await asyncio.sleep(6)
        await js("setRecipe({contrast:.5,saturation:.4,temp:.3,exposure:.5,shadow_amt:.6,shadow_hue:220},'t')"); await asyncio.sleep(5)
        out = {"orig_loaded": await js("document.querySelector('#orig').naturalWidth>100"), "wrap_px": await js("[$('#wrap').style.width,$('#wrap').style.height]"),
               "cmp_on": await js("$('#wrap').classList.contains('cmp')")}
        # drag the divider to 30 % with real pointer events
        await js("(()=>{const w=$('#wrap'),r=w.getBoundingClientRect(),x=r.left+r.width*.3,y=r.top+r.height/2;"
                 "w.dispatchEvent(new PointerEvent('pointerdown',{clientX:x,clientY:y,pointerId:1,bubbles:true}));"
                 "w.dispatchEvent(new PointerEvent('pointerup',{clientX:x,clientY:y,pointerId:1,bubbles:true}))})()")
        out["pos_after_drag"] = round(await js("pos"), 2); out["css_x"] = await js("$('#wrap').style.getPropertyValue('--x')")
        await js("$('#cmp').click()"); out["cmp_off_hides_orig"] = (await js("getComputedStyle($('#orig')).display")) == "none"
        await js("$('#cmp').click()"); await asyncio.sleep(.5)
        open(OUT, "wb").write(base64.b64decode((await cmd("Page.captureScreenshot", format="png"))["data"]))
        out["js_errors"] = errs; print(json.dumps(out, indent=1))
    finally: p.terminate()
asyncio.run(main())
