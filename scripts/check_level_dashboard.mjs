// Optional browser regression against a real generated dashboard, not a mock dataset.
import assert from "node:assert/strict"
import { mkdir, readFile } from "node:fs/promises"
import { createRequire } from "node:module"
import { resolve } from "node:path"
import { pathToFileURL } from "node:url"

const [folder, playwright, screenshots] = process.argv.slice(2)
if (!folder)
  throw new Error("Expected dashboard directory [playwright-core path] [new screenshots directory]")
const { chromium } = createRequire(import.meta.url)(playwright ? resolve(playwright) : "playwright-core")
const { meta, events, frameSeries } = JSON.parse(await readFile(resolve(folder, "data.json"), "utf8"))
const url = pathToFileURL(resolve(folder, "index.html")).href
if (screenshots) await mkdir(screenshots)
const browser = await chromium.launch({ channel: "chrome", headless: true })
try {
  for (const [width, height] of [
    [1440, 900],
    [375, 812],
  ]) {
    const page = await browser.newPage({ viewport: { width, height } })
    const errors = []
    page.on("pageerror", (error) => errors.push(error.message))
    page.on("requestfailed", (request) => {
      if (request.failure()?.errorText !== "net::ERR_ABORTED") errors.push(request.url())
    })
    const at = (selector) => page.locator(selector)
    const shot = async (selector, name) => {
      if (screenshots)
        await at(selector).screenshot({ path: resolve(screenshots, name + "-" + width + ".png") })
    }
    const fits = async () =>
      assert.ok(
        await page.evaluate(
          () =>
            document.documentElement.scrollWidth <= innerWidth &&
            [
              ...document.querySelectorAll(
                "#inspector, .table-wrap, .view-heading, #sample-controls, .replay-info",
              ),
            ].every((el) => el.scrollWidth <= el.clientWidth + 1),
        ),
      )
    await page.goto(url)
    await fits()
    assert.equal(await at("#ids button").count(), events.length)
    assert.equal(await at('[data-tab="replay"]').isVisible(), meta.replay)
    if (events.length) {
      assert.ok(
        await at("#flow-canvas").evaluate((c) =>
          c
            .getContext("2d")
            .getImageData(0, 0, c.width, c.height)
            .data.some((value) => value !== 0),
        ),
      )
      const event = events.find((e) => e.trackerClass !== e.className) ?? events[0]
      await at('#ids button[aria-label="Inspect track ' + event.trackId + '"]').click()
      assert.equal(await at("#track-picker").inputValue(), String(event.trackId))
      const samples = event.samples ?? []
      if (samples.length) {
        const current = samples.find((s) => frameSeries[s.index].processedFrame === event.completionFrame)
        assert.equal(await at("#inspect-display").innerText(), current.display)
        assert.equal(await at("#inspect-tracker").innerText(), current.tracker)
        assert.equal(await at("#inspect-detector").innerText(), current.detector ?? "Unavailable")
        assert.equal(await at("#inspect-speed").innerText(), current.speedKmh.toFixed(1) + " km/h")
        const status = current.queue ? current.queue.region || "Not flagged" : "not evaluated"
        assert.ok((await at("#inspect-queue").innerText()).includes(status))
        if (meta.sampleFrames && current.box) await at("#vehicle-crop").waitFor()
        await shot(".flow-layout", "inspect")
        await at("#sample-range").press("Home")
        const first = frameSeries[samples[0].index].sourceFrame
        assert.ok((await at("#sample-time").innerText()).includes("Frame " + first))
        if (meta.sampleFrames) {
          await page.waitForFunction((f) => {
            const image = document.querySelector("#scene-image")
            return image.complete && image.naturalWidth && image.src.endsWith("/" + f + ".jpg")
          }, first)
        }
      }
      await fits()
      await at('[data-tab="evidence"]').click()
      await fits()
      const index = events.findIndex((e) =>
        events.some((o) => o.trackId !== e.trackId && o.completionFrame === e.completionFrame),
      )
      const selected = Math.max(0, index)
      if (meta.replay)
        await at("video").evaluate((v) => {
          const presented = (_, frame) => {
            v.dataset.presented = String(frame.mediaTime)
            v.requestVideoFrameCallback(presented)
          }
          v.requestVideoFrameCallback(presented)
        })
      await at("#evidence-body tr").nth(selected).locator("td").nth(2).click()
      const movement = events[selected]
      if (meta.replay) {
        const frame = frameSeries.findIndex((f) => f.processedFrame === movement.completionFrame)
        await page.waitForFunction(
          ([i, count]) => {
            const v = document.querySelector("video")
            return (
              v.paused &&
              !v.seeking &&
              v.readyState >= 3 &&
              Math.floor((v.currentTime * count) / v.duration) === i &&
              Math.round((Number(v.dataset.presented) * count) / v.duration) === i
            )
          },
          [frame, frameSeries.length],
        )
        const ids = events.filter((e) => e.completionFrame === movement.completionFrame)
        assert.equal(await at("#replay-events button").count(), ids.length)
        for (const e of ids)
          await at('#replay-events [aria-label="Inspect track ' + e.trackId + '"]').waitFor()
        await shot("#view-replay", "replay")
        await fits()
      } else {
        assert.equal(await at("#track-picker").inputValue(), String(movement.trackId))
      }
    }
    assert.deepEqual(errors, [])
    await page.close()
    console.log(
      width +
        "px: " +
        events.length +
        " movements, replay=" +
        meta.replay +
        ", source frames=" +
        !!meta.sampleFrames,
    )
  }
} finally {
  await browser.close()
}
