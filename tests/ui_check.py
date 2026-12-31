"""Drive the real UI in headless Chromium over CDP: python3 tests/ui_check.py <url-with-token> [shot_dir]
Dev-only (needs `chromium` and the `websockets` package, neither is required to run the app)."""
import asyncio, json, subprocess, sys, time, urllib.request
import websockets

URL, SHOTS = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "/tmp")

async def main():
    p = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=9333",
                          "--window-size=1400,850", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json")); break
            except Exception:
                time.sleep(.25)
        ws = await websockets.connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_size=2**26)
        n, errs = 0, []

        async def cmd(m, **kw):
            nonlocal n
            n += 1; i = n
            await ws.send(json.dumps({"id": i, "method": m, "params": kw}))
            while True:
                r = json.loads(await ws.recv())
                if r.get("method") == "Runtime.exceptionThrown": errs.append(r["params"]["exceptionDetails"]["text"] + str(r["params"]["exceptionDetails"].get("exception", {}).get("description", "")))
                if r.get("method") == "Runtime.consoleAPICalled" and r["params"]["type"] == "error": errs.append(str(r["params"]["args"]))
                if r.get("id") == i: return r.get("result", {})

        async def js(e):
            r = await cmd("Runtime.evaluate", expression=e, awaitPromise=True, returnByValue=True)
            return r.get("result", {}).get("value")
        await cmd("Runtime.enable"); await cmd("Page.enable")
        await cmd("Page.navigate", url=URL); await asyncio.sleep(5)
        src0 = await js("document.querySelector('#pic').src")
        await js("[...document.querySelectorAll('#looks button')].find(b=>b.textContent=='Teal & Orange').click()"); await asyncio.sleep(5)
        src1 = await js("document.querySelector('#pic').src")
        await js("document.querySelector('nav button[data-t=adj]').click()")
        await js("(()=>{const i=document.querySelector('input[data-k=exposure]');i.value=1;i.dispatchEvent(new Event('input'))})()"); await asyncio.sleep(5)
        src2 = await js("document.querySelector('#pic').src")
        out = {"R.exposure": await js("R.exposure"), "R.contrast": await js("R.contrast"), "versions": await js("VERS.length"),
               "img_changed_on_look": src0 != src1, "img_changed_on_slider": src1 != src2,
               "img_ok": await js("document.querySelector('#pic').naturalWidth>100"), "sliders": await js("document.querySelectorAll('#t-adj input').length")}
        await js("document.querySelector('nav button[data-t=exp]').click()")
        await js("document.querySelector('#exp').click()"); await asyncio.sleep(25)
        out["export_msg"] = ((await js("document.querySelector('#expout').textContent")) or 'NONE')[:140]
        shot = await cmd("Page.captureScreenshot", format="png")
        import base64; open(f"{SHOTS}/ui_interact.png", "wb").write(base64.b64decode(shot["data"]))
        out["js_errors"] = errs
        print(json.dumps(out, indent=1))
    finally:
        p.terminate()
asyncio.run(main())
