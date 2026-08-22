// Browser acceptance on a generated file:// replay. No server or browser security overrides.
import assert from "node:assert/strict"
import { access, mkdir } from "node:fs/promises"
import { createRequire } from "node:module"
import { resolve } from "node:path"
import { pathToFileURL } from "node:url"

const [folder, playwright, screenshots, exhaustive] = process.argv.slice(2)
if (!folder) throw Error("Expected replay directory [playwright-core path] [new screenshots directory] [--all]")
const { chromium } = createRequire(import.meta.url)(playwright ? resolve(playwright) : "playwright-core")
if (screenshots) await mkdir(screenshots)
const url = pathToFileURL(resolve(folder, "index.html")).href
const browser = await chromium.launch({ channel: "chrome", headless: true })
const errors = []
try {
  for (const width of [1440, 375]) {
    const page = await browser.newPage({ viewport: { width, height: width === 375 ? 812 : 900 } })
    page.setDefaultTimeout(15000)
    page.on("pageerror", e => errors.push(e.message))
    page.on("request", req => { if (!req.url().startsWith("file:")) errors.push(req.url()) })
    page.on("requestfailed", req => {
      if (req.failure()?.errorText !== "net::ERR_ABORTED") errors.push(req.url())
    })
    const at = sel => page.locator(sel)
    const click = sel => at(sel).click()
    const read = sel => at(sel).textContent()
    const frame = async () => Number(await at("#app").getAttribute("data-index"))
    const wait = i => page.waitForFunction(index => {
      const film = document.querySelector("video")
      return !film.seeking && Number(document.querySelector("#app").dataset.index) === index &&
        Math.floor(film.currentTime * window.PULSE_DATA.map.fps) === index
    }, i)
    const seek = async i => {
      await at("#seek").evaluate((node, index) => {
        node.value = String(index)
        node.dispatchEvent(new Event("input"))
      }, i)
      await wait(i)
    }
    const fits = async () => {
      const overflows = await page.evaluate(() => {
        const nodes = document.querySelectorAll(
          "html,header,.controls,.metric,.tabs,#rail,.panel,button,.columns,.readings>div,.filters,.profile,.inspect-head")
        return [...nodes].filter(e => e.clientWidth && e.scrollWidth > e.clientWidth + 2)
          .map(e => e.id || e.className || e.tagName)
      })
      assert.deepEqual(overflows, [], "Horizontal overflow at " + width)
    }
    const shot = async (name, selector) => {
      await fits()
      if (!screenshots) return
      const path = resolve(screenshots, name + "-" + width + ".png")
      if (selector) await at(selector).screenshot({ path })
      else await page.screenshot({ path, fullPage: true })
    }
    await page.goto(url, { waitUntil: "domcontentloaded" })
    await at("#app[data-index]").waitFor()
    const { n, length, mapped, classes, firstQueue, peak, selected, crop, bandCount, other } =
      await page.evaluate(() => {
        const { events, frameSeries: frames, map, meta } = window.PULSE_DATA
        const lengths = frames.map(f => Math.max(0, ...f.spans.map(s => s.length)))
        const selected = events.find(t => document.querySelector("#subject").textContent.endsWith("#" + t.trackId))
        const describe = t => t && ({
          id: t.trackId, completion: t.completion, from: t.samples[0].index,
          to: t.samples.at(-1).index, crop: t.colour?.crops[0].index,
        })
        return { n: events.length, length: frames.length, mapped: meta.mappedCount,
          classes: new Set(events.map(e => e.className)).size,
          firstQueue: frames.findIndex(f => f.queued.length), peak: lengths.indexOf(Math.max(...lengths)),
          selected: describe(selected), crop: describe(events.find(t => t.colour)),
          other: describe(events.find(t => !t.journey)), bandCount: map.bands.length }
      })
    const start = await frame()
    await wait(start)
    await shot("opening")
    for (const c of ["map", "camera", "volume"]) {
      assert.ok(await at("#" + c).evaluate(e => e.width > 0 && e.height > 0))
      await shot(c, "#" + c)
    }
    assert.equal(await at("#error").isVisible(), false)
    await click("#export")
    for (const file of await at("#exports a").evaluateAll(list => list.map(a => a.getAttribute("href"))))
      await access(resolve(folder, file))
    await page.keyboard.press("Escape")
    assert.equal(await at("#exports").isVisible(), false)
    await click("#layers")
    const layerList = await at("#layer-menu input").all()
    for (const layer of layerList) {
      const active = await layer.isChecked()
      await layer.click()
      assert.equal(await layer.isChecked(), !active)
      await layer.click()
    }
    await at('[data-layer="aerial"]').uncheck()
    await page.keyboard.press("Escape")
    await shot("geometry", "#map")
    await click("#layers")
    await at('[data-layer="aerial"]').check()
    await page.keyboard.press("Escape")
    await click("#plus")
    assert.equal(await at("#minus").isEnabled(), true)
    await click("#fit")
    assert.equal(await at("#minus").isEnabled(), false)
    await at("#seek").evaluate(node => {
      for (const fraction of [0.8, 0.15, 1, 0, 0.6]) {
        node.value = String(Math.round(fraction * Number(node.max)))
        node.dispatchEvent(new Event("input"))
      }
    })
    await wait(Math.round(0.6 * (length - 1)))
    await seek(start)
    if (selected) {
      // Project a different observed vehicle into the actual canvas viewport,
      // not into a test-only hit target or an internal event handler.
      for (const id of ["map", "camera"]) {
        const candidate = await page.evaluate(id => {
          const { map, meta, events } = window.PULSE_DATA
          const i = Number(document.querySelector("#app").dataset.index)
          const c = document.getElementById(id)
          const w = c.clientWidth, h = c.clientHeight
          const H = id === "map" ? map.height : map.cameraHeight
          const k = Math.min(w / map.width, h / H)
          return events.flatMap(t => {
            const s = t.samples.find(s => s.index === i)
            if (!s || document.querySelector("#subject").textContent.endsWith("#" + t.trackId)) return []
            const [l, a, r, b] = s.box
            const u = id === "map" ? map.left + s.point[0] * map.scale : (l + r) / 2 * map.width / meta.imageWidth
            const v = id === "map" ? map.top - s.point[1] * map.scale : (a + b) / 2 * H / meta.imageHeight
            const x = w / 2 + k * (u - map.width / 2), y = h / 2 + k * (v - H / 2)
            return x > 45 && x < w - 50 && y > 56 && y < h - 45 ? [{ id: t.trackId, x, y }] : []
          }).sort((a, b) => Math.abs(a.x - w / 2) - Math.abs(b.x - w / 2))[0]
        }, id)
        if (!candidate) continue
        await at("#" + id).click({ position: { x: candidate.x, y: candidate.y } })
        assert.ok((await read("#subject")).endsWith("#" + candidate.id), id + " selection")
        assert.equal(await frame(), start)
      }
    }
    await click("#swap")
    assert.ok(await at("#camera-pane").evaluate(el => el.classList.contains("primary")))
    await shot("swapped")
    await click("#swap")
    assert.equal(await frame(), start)

    await click("#restart")
    await wait(0)
    await shot("start-map", "#map")
    await shot("start-camera", "#camera")
    if (length > 2) {
      await click("#forward")
      await wait(1)
      await click("#back")
      await wait(0)
      await click("#play")
      await page.waitForFunction(() => +document.querySelector("#app").dataset.index >= 2)
      if (await at("#play").getAttribute("aria-label") === "Pause") await click("#play")
      assert.ok(await frame() > 0)
      assert.ok(await at("#film").evaluate(v => v.paused))
    }
    await seek(length - 1)
    await shot("last")
    if (length > 4) {
      await seek(length - 3)
      await click("#play")
      await page.waitForFunction(() => document.querySelector("#film").ended ||
        document.querySelector("#film").paused && Number(document.querySelector("#app").dataset.index) === window.PULSE_DATA.frameSeries.length - 1)
      assert.equal(await frame(), length - 1)
    }
    await click('[data-tab="traffic"]')
    await shot("flow")
    assert.equal(await at("#classes button").count(), classes)
    const sum = sel => at(sel + " strong").evaluateAll(items => items.reduce((n, e) => n + Number(e.textContent), 0))
    assert.equal(await sum("#routes"), mapped)
    assert.equal(await sum("#classes"), n)
    await at("#flow-scope").selectOption("camera")
    assert.equal(await sum("#routes"), n)
    if (n) {
      const group = Number(await at("#routes strong").first().textContent())
      await at("#routes button").first().click()
      assert.equal(await at("#results button").count(), group)
      assert.equal(await at("#route-context").isVisible(), true)
      await shot("group")
      await click("#route-filter")
      await click('[data-tab="traffic"]')
    }
    await click('[data-mode="roads"]')
    assert.equal(await at("#bands button").count(), bandCount)
    if (bandCount) {
      await at("#bands button").first().click()
      await at("#period").selectOption("all")
      await shot("band")
      await click("#clear-band")
    }
    await click('[data-mode="queues"]')
    if (firstQueue !== -1) {
      await at("#queue-jumps button").first().click()
      await wait(firstQueue)
      if (await at("#peak").isEnabled()) {
        await at("#queue-jumps button").last().click()
        await wait(peak)
        assert.ok(parseFloat(await read("#longest")) > 0)
        const highlighted = await at("#camera").screenshot()
        await shot("queue-camera", "#camera")
        await click("#layers")
        await at('[data-layer="queues"]').uncheck()
        await page.keyboard.press("Escape")
        await shot("without-queues", "#camera")
        assert.ok(!highlighted.equals(await at("#camera").screenshot()), "Missing camera queue layer")
        await click("#layers")
        await at('[data-layer="queues"]').check()
        await page.keyboard.press("Escape")
      }
    }
    await shot("queues")
    await at("#queue-measure").selectOption("count")
    await shot("slow")
    await click("#find")
    assert.equal(await at("#results button").count(), n)
    for (const [value, expected] of [["sector", n - mapped], ["journey", mapped], ["queue", null]]) {
      await at("#scope").selectOption(value)
      const count = await at("#results button").count()
      if (expected !== null) assert.equal(count, expected)
      else assert.equal(count, await page.evaluate(() => window.PULSE_DATA.events.filter(e => e.samples.some(s => s.queue.region)).length))
    }
    await click("#clear-filter")
    await at("#query").fill("nonsuch")
    assert.equal(await at("#results button").count(), 0)
    await shot("empty")
    if (classes) {
      await click("#clear-filter")
      await at("#kind").selectOption({ index: 1 })
      const cls = await at("#kind").inputValue()
      assert.equal(await at("#results button").count(), await page.evaluate(c =>
        window.PULSE_DATA.events.filter(e => e.className === c).length, cls))
    }
    for (const trip of [other, selected, crop].filter(Boolean)) {
      await click("#find")
      await at("#query").fill("#" + trip.id)
      assert.equal(await at("#results button").count(), 1)
      await click("#results button")
      await wait(trip.completion)
      assert.ok((await read("#subject")).endsWith("#" + trip.id))
      if (trip === other) assert.equal(await read("#route"), "Not established")
      await at("#sample").press("Home")
      await wait(trip.from)
      await at("#sample").press("End")
      await wait(trip.to)
      if (trip.from > 0 || trip.to < length - 1) {
        await seek(trip.from > 0 ? 0 : length - 1)
        assert.equal(await at("#outside").isVisible(), true)
        assert.equal(await read("#velocity"), "\u2014")
        await click("#return")
        await wait(trip.from)
      }
      if (trip === crop) {
        await click("#evidence summary")
        assert.ok(await at("#crops img").evaluateAll(imgs => imgs.length && imgs.every(img => img.naturalWidth > 0)))
        await shot("crops", "#colours")
        await at("#crops button").first().click()
        await wait(trip.crop)
      }
    }
    if (width === 1440 && n) {
      const shortest = await page.evaluate(() => {
        const trip = window.PULSE_DATA.events.reduce((a, b) => a.samples.length <= b.samples.length ? a : b)
        return { id: trip.trackId, end: trip.samples.at(-1).index }
      })
      await click("#find")
      await at("#query").fill(String(shortest.id))
      await at("#query").press("Enter")
      await at("#rate").selectOption("4")
      await click("#play-trip")
      await page.waitForFunction(end => document.querySelector("#film").paused &&
        !document.querySelector("#film").seeking && Number(document.querySelector("#app").dataset.index) === end,
        shortest.end, { timeout: 40000 })
      assert.equal(await frame(), shortest.end)
    }
    if (width === 1440 && exhaustive === "--all" && n) {
      const visited = await page.evaluate(async () => {
        const $ = s => document.querySelector(s)
        const video = $("#film"), app = $("#app"), data = window.PULSE_DATA
        const ids = new Set()
        for (const t of data.events) {
          $('[data-tab="movements"]').click()
          $("#query").value = "#" + t.trackId
          $("#query").dispatchEvent(new Event("input"))
          const row = $("#results button")
          if (row?.dataset.track !== String(t.trackId)) throw Error("Missing row " + t.trackId)
          row.click()
          const started = performance.now()
          while (Number(app.dataset.index) !== t.completion || video.seeking) {
            if (performance.now() - started > 6000) throw Error("Seek failed " + t.trackId)
            await new Promise(requestAnimationFrame)
          }
          const s = t.samples.find(s => s.index === t.completion)
          if ($("#source-frame").textContent !== "F" + data.frameSeries[t.completion].sourceFrame ||
              !$("#subject").textContent.endsWith("#" + t.trackId) ||
              Math.floor(video.currentTime * data.map.fps) !== t.completion ||
              Number($("#velocity").textContent) !== s.speedKmh ||
              Number($("#accel").textContent) !== s.acceleration ||
              $("#bearing").textContent !== (s.heading == null ? "\u2014" : s.heading + "\u00b0") ||
              ($("#route").textContent !== "Not established") !== !!t.journey) {
            throw Error("Mismatched evidence " + t.trackId)
          }
          ids.add(t.trackId)
        }
        return ids.size
      })
      assert.equal(visited, n)
      console.log("Verified " + visited + " individual movement selections at completion")
    }
    assert.deepEqual(errors, [])
    await page.close()
    console.log(width + "px: " + length + " samples, " + n + " movements, " + mapped + " mapped, passed")
  }
} finally {
  await browser.close()
}
