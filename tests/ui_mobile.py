"""Phone-size screenshots of each tab: python3 tests/ui_mobile.py <url-with-token> <out_dir>   (dev-only, needs chromium + websockets)"""
import asyncio, base64, json, subprocess, sys, time, urllib.request
import websockets
URL, OUT = sys.argv[1], sys.argv[2]
async def main():
    p = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=9334", "about:blank"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try: tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9334/json")); break
            except Exception: time.sleep(.25)
        ws = await websockets.connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_size=2**26)
        n = 0
        async def cmd(m, **kw):
            nonlocal n; n += 1; i = n
            await ws.send(json.dumps({"id": i, "method": m, "params": kw}))
            while True:
                r = json.loads(await ws.recv())
                if r.get("id") == i: return r.get("result", {})
        async def js(e): return (await cmd("Runtime.evaluate", expression=e, awaitPromise=True, returnByValue=True)).get("result", {}).get("value")
        await cmd("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=2, mobile=True)
        await cmd("Page.navigate", url=URL); await asyncio.sleep(6)
        for tab in ("looks", "adj", "ai", "exp"):
            await js(f"document.querySelector('nav button[data-t={tab}]').click()"); await asyncio.sleep(1)
            open(f"{OUT}/m_{tab}.png", "wb").write(base64.b64decode((await cmd("Page.captureScreenshot", format="png"))["data"]))
        print("overflow-x:", await js("document.documentElement.scrollWidth > innerWidth"))
    finally: p.terminate()
asyncio.run(main())
