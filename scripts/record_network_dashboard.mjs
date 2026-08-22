// Sample-accurate tour of the offline interface, not a second overlay renderer.
import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { once } from "node:events"
import { createRequire } from "node:module"
import { resolve } from "node:path"
import { pathToFileURL } from "node:url"

const [folder, playwright, movie, mode] = process.argv.slice(2)
if (!movie || (mode && mode !== "--continuous"))
  throw Error("Expected replay directory, playwright-core path and a new MP4 path [--continuous]")
const { chromium } = createRequire(import.meta.url)(resolve(playwright))
const browser = await chromium.launch({ channel: "chrome", headless: true })
const errors = []
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
  const at = sel => page.locator(sel)
  const click = sel => at(sel).click()
  page.on("pageerror", e => errors.push(e.message))
  await page.goto(pathToFileURL(resolve(folder, "index.html")).href, { waitUntil: "domcontentloaded" })
  await at("#app[data-index]").waitFor()
  const plan = await page.evaluate(() => {
    const { events, map, frameSeries } = window.PULSE_DATA
    const color = events.filter(e => e.colour?.crops.length > 1)
    const car = color.find(e => ["red", "blue", "yellow"].includes(e.colour.vote) &&
      e.colour.crops.every(c => c.colour === e.colour.vote) && e.journey) ?? color[0]
    const route = t => [t.journey.origin, t.journey.destination].map(key => map.arms[key].name).join(" \u2192 ")
    const mapped = events.filter(e => e.journey)
    const byLength = (a, b) => b.samples.length - a.samples.length
    const turn = mapped.filter(t => {
      const entry = map.arms[t.journey.origin].inbound, exit = map.arms[t.journey.destination].outbound
      const [a, b] = [map.corridors[entry], map.corridors[exit]]
      const bearing = r => Math.atan2(r[3][1] - r[0][1], r[3][0] - r[0][0])
      return Math.cos(bearing(a) - bearing(b)) < 0.75
    }).sort(byLength)[0] ?? mapped[0]
    const peak = frameSeries.map(f => Math.max(0, ...f.spans.map(s => s.length)))
    const start = Number(document.querySelector("#app").dataset.index)
    return {
      start, length: frameSeries.length, fps: map.fps,
      car: car && { id: car.trackId, start: car.colour.crops[0].index, end: car.samples.at(-1).index },
      route: turn && { id: turn.trackId, group: route(turn), at: turn.completion,
        start: turn.samples[0].index, end: turn.samples.at(-1).index },
      peak: peak.indexOf(Math.max(...peak)),
      band: map.bands.findIndex(b => b.name === events.flatMap(t => t.samples)
        .find(s => s.index === start && s.queue.region && s.band !== "unresolved")?.band)
    }
  })
  const encoder = spawn("ffmpeg", [
    "-n", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(plan.fps),
    "-vcodec", "mjpeg", "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
    "-threads", "3", "-crf", "16", "-movflags", "+faststart", resolve(movie),
  ], { stdio: ["pipe", "ignore", "inherit"], windowsHide: true })
  const done = once(encoder, "close")
  let recorded = 0
  const choose = async id => {
    await click("#find")
    await at("#query").fill("#" + id)
    await click("#results button")
  }
  const segment = async (name, first, count, track = null) => {
    await page.mouse.move(2, 2)
    const start = Math.max(0, Math.min(first, plan.length - count))
    console.log(name, "tick", start, "frames", count)
    for (let i = start; i < Math.min(plan.length, start + count); i++) {
      await at("#seek").evaluate((input, index) => {
        input.value = String(index)
        input.dispatchEvent(new Event("input"))
      }, i)
      await page.waitForFunction(index =>
        Number(document.querySelector("#app").dataset.index) === index && !document.querySelector("video").seeking, i)
      if (track !== null) {
        assert.ok(await page.evaluate(({ i, track }) => {
          const $ = id => document.getElementById(id)
          const t = window.PULSE_DATA.events.find(t => t.trackId === track)
          const sample = t.samples.find(s => s.index === i)
          return $("outside").hidden && $("subject").textContent.endsWith("#" + track)
            && Number($("velocity").textContent) === sample.speedKmh
            && $("source-frame").textContent === "F" + window.PULSE_DATA.frameSeries[i].sourceFrame
        }, { i, track }), "Unexpected vehicle or source frame at sample " + i)
      }
      const bytes = await page.screenshot({ type: "jpeg", quality: 95 })
      if (!encoder.stdin.write(bytes)) await once(encoder.stdin, "drain")
      recorded++
    }
  }
  const tour = async () => {
    await segment("Mapped vehicle and source", plan.start - 8, 22)
    if (plan.car) {
      await choose(plan.car.id)
      await click("#swap")
      await click("#evidence summary")
      await at("#crops img").first().waitFor()
      const start = Math.min(plan.car.end - 22, plan.car.start)
      await segment("Native colour evidence #" + plan.car.id, start, 12)
      await click("#evidence summary")
      await at("#inspect").evaluate(e => e.scrollTop = 0)
      await segment("Camera view", start + 12, 11)
      await click("#swap")
    }
    if (plan.route) {
      const { id, group, at: turn, start, end } = plan.route
      await click('[data-tab="traffic"]')
      await at("#routes").getByText(group, { exact: true }).click()
      const first = Math.max(start, Math.min(turn - 18, end - 37))
      await segment("Full recorded paths " + group, first, 13)
      await at("#results button[data-track='" + id + "']").click()
      await segment("Selected path #" + id, first + 13, 25)
    }
    if (plan.band >= 0) {
      await click('[data-tab="traffic"]')
      await click('[data-mode="roads"]')
      await at("#bands button").nth(plan.band).click()
      await segment("Section metrics", plan.start + 17, 16)
    }
    await click('[data-tab="traffic"]')
    await click('[data-mode="queues"]')
    await segment("Queue extent", plan.peak - 16, 24)
  }
  const continuous = async () => {
    // Editorial selection only: follow a real movement until it leaves. Prefer
    // mapped, queued examples and vary classes. No change to the analysis.
    const windows = await page.evaluate(() => {
      const { events, frameSeries, map } = window.PULSE_DATA
      const result = [], shown = new Map()
      const end = t => t.samples.at(-1).index
      for (let i = 0; i < frameSeries.length;) {
        const active = events.filter(t => t.samples[0].index <= i && end(t) >= i)
        const long = active.filter(t => end(t) - i >= Math.round(map.fps * 3))
        const mapped = long.filter(t => t.journey)
        const queued = t => t.samples.filter(s => s.index >= i && s.queue.region).length
        const seen = t => shown.get(t.className) ?? -1
        const trip = mapped.length
          ? mapped.sort((a, b) => queued(b) - queued(a) || seen(a) - seen(b) || end(b) - end(a))[0]
          : long.sort((a, b) => end(a) - end(b))[0] ?? active.sort((a, b) => end(b) - end(a))[0]
        if (!trip) {
          const previous = result.at(-1)
          if (previous?.id === null) previous.count++
          else result.push({ first: i, count: 1, id: null })
          i++
          continue
        }
        shown.set(trip.className, i)
        result.push({ first: i, count: end(trip) + 1 - i, id: trip.trackId })
        i = end(trip) + 1
      }
      return result
    })
    for (const w of windows) {
      if (w.id !== null) await choose(w.id)
      await segment(w.id === null ? "No movement" : "#" + w.id, w.first, w.count, w.id)
    }
    assert.equal(recorded, plan.length)
  }
  try {
    if (mode === "--continuous") await continuous()
    else await tour()
  } finally {
    encoder.stdin.end()
    const [code] = await done
    assert.equal(code, 0, "FFmpeg encode")
  }
  assert.deepEqual(errors, [])
  console.log("Tour:", recorded, "frames,", (recorded / plan.fps).toFixed(2), "s")
} finally {
  await browser.close()
}
