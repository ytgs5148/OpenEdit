"""Movie style + copy-a-look through the page: python3 tests/ui_looks.py <url> <out-prefix> <reference.jpg>   (dev-only; runs Claude)"""
import asyncio, base64, io, json, subprocess, sys, time, urllib.request
import websockets
from PIL import Image
URL, OUT, REF = sys.argv[1:4]


async def main():
    p = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", "--remote-debugging-port=9361", "--window-size=1300,900", "about:blank"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9361/json"))
                break
            except Exception:
                time.sleep(.25)
        ws = await websockets.connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_size=2**27)
        n = 0

        async def cmd(m, **kw):
            nonlocal n
            n += 1
            i = n
            await ws.send(json.dumps({"id": i, "method": m, "params": kw}))
            while True:
                r = json.loads(await ws.recv())
                if r.get("id") == i:
                    return r.get("result", {})

        async def js(e):
            return (await cmd("Runtime.evaluate", expression=e, awaitPromise=True, returnByValue=True)).get("result", {}).get("value")

        async def until(e, sec):
            for _ in range(sec):
                if await js(e):
                    return True
                await asyncio.sleep(1)
            return False

        async def grade(name):
            t = time.time()
            await js("$('#go').click()")
            ok = await until("!$('#go').disabled", 900)
            await asyncio.sleep(4)
            passes = await js("document.querySelectorAll('#ainotes .note').length")
            first = await js("($('#ainotes .note')||{}).textContent")
            data = await js("fetch($('#pic').src).then(r=>r.blob()).then(b=>new Promise(res=>{const f=new FileReader();f.onload=()=>res(f.result);f.readAsDataURL(b)}))")
            Image.open(io.BytesIO(base64.b64decode(data.split(",")[1]))).convert("RGB").save(f"{OUT}_{name}.jpg")
            print(name, "finished", ok, "| passes", passes, "| %.0fs |" % (time.time() - t), (first or "")[:220], flush=True)
        await cmd("Page.navigate", url=URL)
        assert await until("typeof S!=='undefined'&&S&&$('#pic').naturalWidth>0", 60)
        print("movies listed:", await js("$('#movie').options.length-1"), "| passes default:", await js("$('#rounds').value"))
        await js("$('#movie').value='The Matrix'")
        await grade("matrix")
        await js("$('#movie').value='';$('#rst')&&$('#rst').click()")
        doc = await cmd("DOM.getDocument")
        node = await cmd("DOM.querySelector", nodeId=doc["root"]["nodeId"], selector="#ref")
        await cmd("DOM.setFileInputFiles", files=[REF], nodeId=node["nodeId"])
        assert await until("!!REF", 60), "reference did not upload"
        print("reference:", await js("$('#refname').textContent"), "| files open:", await js("FILES.length"))
        open(f"{OUT}_page.png", "wb").write(base64.b64decode((await cmd("Page.captureScreenshot", format="png"))["data"]))
        await grade("copied")
    finally:
        p.terminate()
asyncio.run(main())
