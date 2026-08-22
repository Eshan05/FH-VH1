"use strict";
{
    const { meta, kpis, keyFinding, events, frameSeries: frames, ...stats } = window.L3_DATA;
    const el = (id) => document.getElementById(id);
    const video = document.querySelector("video");
    const tabs = document.querySelectorAll(".tab");
    const modes = document.querySelectorAll(".segment");
    const duration = Math.max(frames.length / meta.samplingFps, frames[frames.length - 1].time + 1 / meta.samplingFps);
    document.querySelector(".scene-shell").style.aspectRatio =
        meta.imageWidth + " / " + meta.imageHeight;
    for (const threshold of document.querySelectorAll(".slow-kmh"))
        threshold.textContent = String(meta.slowKmh);
    const limits = meta.criteria;
    el("movement-criteria").textContent =
        "Sector changes, not verified turns. At least " +
            limits.minimum_observations +
            " observations, " +
            limits.minimum_displacement_pixels +
            " px displacement, endpoints at least " +
            limits.minimum_endpoint_radius_pixels +
            " px from centre and a pass within " +
            limits.maximum_center_pass_radius_pixels +
            " px.";
    el("source-meta").textContent = [
        meta.location,
        Math.round(meta.sourceStartSeconds) + "s start",
        duration.toFixed(1) + "s sample",
        meta.stabilized ? "DJI + Stabilo" : "DJI telemetry",
    ].join("  /  ");
    Object.entries({
        tracks: kpis.persistentTracksSeen,
        vehicles: kpis.vehicleMovements,
        pedestrians: kpis.pedestrianCrossings,
        slow: kpis.peakStoppedOrSlow,
        speed: kpis.medianMovingSpeedKmh,
    }).forEach(([id, value]) => (el("kpi-" + id).textContent = String(value)));
    el("finding-title").textContent = keyFinding.title;
    el("finding-body").textContent = keyFinding.body;
    el("occupancy-disclaimer").textContent = stats.interpretation.disclaimer;
    function bars(id, values) {
        const max = Math.max(1, ...values.map((v) => v[1]));
        for (const [label, value] of values) {
            const row = document.createElement("div");
            row.className = "bar";
            row.innerHTML = "<span></span><i></i><b></b>";
            row.firstElementChild.textContent = label;
            row.querySelector("i").style.width = (value / max) * 100 + "%";
            row.lastElementChild.textContent = String(value);
            el(id).append(row);
        }
    }
    bars("classes", Object.entries(stats.classCounts));
    bars("speed-histogram", stats.speedHistogram.map((b) => [b.label, b.count]));
    bars("arm-bars", stats.slowOccupancyByArm.flatMap((b) => [
        [b.arm + " med", b.median],
        [b.arm + " peak", b.peak],
    ]));
    function canvas(id) {
        const c = el(id);
        const w = c.clientWidth, h = c.clientHeight;
        c.width = w * 2;
        c.height = h * 2;
        const ctx = c.getContext("2d");
        ctx.scale(2, 2);
        return { ctx, w, h };
    }
    function chart(id, keys) {
        const { ctx, w, h } = canvas(id);
        if (!w)
            return;
        const peak = frames.reduce((max, f) => Math.max(max, ...keys.map((k) => f[k])), 1);
        const top = Math.ceil(peak / 4) * 4;
        const x = (t) => 34 + (t / duration) * (w - 60);
        const y = (v) => h - 30 - (v / top) * (h - 46);
        ctx.font = "12px Segoe UI";
        ctx.fillStyle = "#465851";
        for (let i = 0; i <= 4; i++) {
            const v = (i * top) / 4, t = (i * duration) / 4;
            ctx.fillText(String(v), 2, y(v) + 4);
            ctx.fillText(+t.toFixed(2) + "s", x(t) - 10, h - 7);
            ctx.fillStyle = "#d7ddd8";
            ctx.fillRect(x(0), y(v), w - 60, 1);
            ctx.fillStyle = "#465851";
        }
        keys.forEach((key, i) => {
            ctx.strokeStyle = ["#087f73", "#983073", "#ae5500"][i];
            ctx.lineWidth = 2;
            ctx.beginPath();
            frames.forEach((f, j) => {
                if (j && key === "completed")
                    ctx.lineTo(x(f.time), y(frames[j - 1][key]));
                ctx.lineTo(x(f.time), y(f[key]));
            });
            ctx.lineTo(x(duration), y(frames[frames.length - 1][key]));
            ctx.stroke();
        });
    }
    const route = (e) => e.origin + " → " + e.destination;
    const mode = (e) => (e.className === "person" ? "pedestrian" : "vehicle");
    const picker = el("track-picker");
    const scrubber = el("sample-range");
    const scene = el("flow-canvas");
    const sceneImage = el("scene-image");
    const crop = el("vehicle-crop");
    const sources = {
        tracker: "Tracker",
        compact: "Compact size",
        narrow: "Narrow profile",
        ambiguous: "Car fallback",
        detector: "Detector votes",
    };
    const speed = (value) => value.toFixed(1) + " km/h";
    const timestamp = (f) => (f.sourceTime ?? meta.sourceStartSeconds + f.time).toFixed(3) + " s";
    const byTick = new Map(frames.map((f, i) => [f.processedFrame, i]));
    function completionIndex(e) {
        const index = byTick.get(e.completionFrame);
        if (index !== undefined)
            return index;
        // Older handoffs have only the original source clock, not a tick index.
        const target = e.completionTimeSeconds - meta.sourceStartSeconds;
        return frames.reduce((best, f, i) => (Math.abs(f.time - target) < Math.abs(frames[best].time - target) ? i : best), 0);
    }
    const completions = new Map();
    for (const e of events) {
        const i = completionIndex(e);
        if (!completions.has(i))
            completions.set(i, []);
        completions.get(i).push(e);
    }
    let filter = "all", selection = "";
    let track;
    let shown = [];
    function trackButton(e, text) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "track-button";
        button.textContent = text;
        button.setAttribute("aria-label", "Inspect track " + e.trackId);
        button.onclick = () => inspect(e);
        return button;
    }
    function inspect(e) {
        const switching = el("view-flow").hidden;
        if (switching)
            selectMode("all");
        track = e;
        const index = e.samples?.findIndex((s) => s.index === completionIndex(e)) ?? -1;
        scrubber.max = String(Math.max(0, (e.samples?.length ?? 0) - 1));
        scrubber.value = String(Math.max(0, index));
        show("flow");
        const panel = el("view-flow");
        if (switching || panel.getBoundingClientRect().top < 0)
            panel.scrollIntoView();
    }
    function sourceImage(sample) {
        const number = sample && frames[sample.index].sourceFrame;
        const synced = meta.sampleFrames && number !== undefined;
        const url = synced ? "assets/frames/" + number + ".jpg" : "assets/intersection.jpg";
        el("reference-label").hidden = !track || !!synced;
        crop.hidden = true;
        const updateCrop = () => {
            if (!synced || !sample?.box)
                return;
            const [x1, y1, x2, y2] = sample.box;
            const w = sceneImage.naturalWidth, h = sceneImage.naturalHeight;
            const size = Math.min(w, h * 1.5, Math.max(48, (1.65 * (x2 - x1) * w) / meta.imageWidth, (2.4 * (y2 - y1) * h) / meta.imageHeight));
            const x = Math.max(0, Math.min(w - size, ((x1 + x2) * w) / meta.imageWidth / 2 - size / 2));
            const y = Math.max(0, Math.min(h - size / 1.5, ((y1 + y2) * h) / meta.imageHeight / 2 - size / 3));
            const ctx = crop.getContext("2d");
            ctx.drawImage(sceneImage, x, y, size, size / 1.5, 0, 0, crop.width, crop.height);
            crop.hidden = false;
        };
        sceneImage.onload = updateCrop;
        sceneImage.onerror = () => {
            if (synced)
                sourceImage();
        };
        if (sceneImage.getAttribute("src") !== url || !sceneImage.naturalWidth)
            sceneImage.src = url;
        else if (sceneImage.complete)
            updateCrop();
    }
    function describeSample() {
        if (!track)
            return;
        const sample = track.samples?.[scrubber.valueAsNumber];
        sourceImage(sample);
        el("sample-controls").hidden = !sample;
        el("sample-replay").hidden = !meta.replay;
        if (sample) {
            const f = frames[sample.index];
            el("sample-time").textContent = timestamp(f) + " / Frame " + f.sourceFrame;
            scrubber.setAttribute("aria-valuetext", el("sample-time").textContent);
        }
        el("inspect-detector").textContent = sample?.detector ?? "Unavailable";
        el("inspect-tracker").textContent = sample?.tracker ?? track.trackerClass ?? "Unavailable";
        el("inspect-display").textContent = sample?.display ?? track.className;
        el("inspect-basis").textContent = sample ? (sources[sample.basis] ?? sample.basis) : "Unavailable";
        el("inspect-speed").textContent = sample ? speed(sample.speedKmh) : "Unavailable";
        el("inspect-median").textContent = speed(track.medianSpeedKmh);
        const q = sample?.queue;
        el("inspect-queue").textContent = !q
            ? "Queue not evaluated"
            : (q.region ? "Queued on " + q.region : "Not flagged") + " / " + meta.queueMethod;
        el("inspect-arrival").textContent = q?.arrival ? "Arrival: " + q.arrival : "";
        el("inspect-extension").textContent = q?.extension ? "Extension: " + q.extension : "";
    }
    function drawPaths() {
        const { ctx, w, h } = canvas("flow-canvas");
        if (!w)
            return;
        const sx = w / meta.imageWidth, sy = h / meta.imageHeight;
        const hits = [];
        for (const event of track ? [track] : shown) {
            const samples = event.samples;
            const current = track && samples?.length ? scrubber.valueAsNumber : undefined;
            const points = samples?.length ? samples.map((s) => [s.x, s.y]) : event.points;
            const path = new Path2D();
            const color = mode(event) === "vehicle" ? "#49ffff" : "#ffbc36";
            let x = 0, y = 0;
            points.forEach(([px, py], i) => {
                if (current !== undefined && i > current)
                    return;
                x = px * sx;
                y = py * sy;
                path.lineTo(x, y);
            });
            if (current !== undefined) {
                ctx.beginPath();
                ctx.moveTo(x, y);
                for (const [px, py] of points.slice(current + 1))
                    ctx.lineTo(px * sx, py * sy);
                ctx.setLineDash([6, 4]);
                ctx.strokeStyle = "#102021";
                ctx.lineWidth = 4;
                ctx.stroke();
                ctx.strokeStyle = color;
                ctx.lineWidth = 2;
                ctx.stroke();
                ctx.setLineDash([]);
            }
            ctx.strokeStyle = "#102021";
            ctx.lineWidth = 6;
            ctx.stroke(path);
            ctx.fillStyle = ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            ctx.stroke(path);
            ctx.beginPath();
            ctx.arc(x, y, track ? 7 : 5, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = "#102021";
            ctx.lineWidth = 2;
            ctx.stroke();
            hits.push({ path, event });
        }
        // Hit-test the actual displayed stroke with a wider target for touch.
        ctx.lineWidth = 18;
        ctx.lineCap = "round";
        hits.reverse();
        const hit = (e) => hits.find(({ path }) => ctx.isPointInStroke(path, (e.offsetX * scene.width) / w, (e.offsetY * scene.height) / h));
        scene.onpointermove = track
            ? null
            : (e) => {
                scene.style.cursor = hit(e) ? "pointer" : "default";
            };
        scene.style.cursor = "default";
        scene.onclick = track
            ? null
            : (e) => {
                const selected = hit(e);
                if (selected)
                    inspect(selected.event);
            };
    }
    function flow() {
        if (el("view-flow").hidden)
            return;
        const groups = new Map();
        for (const event of events) {
            if (filter !== "all" && mode(event) !== filter)
                continue;
            const key = route(event) + " / " + mode(event);
            if (!groups.has(key))
                groups.set(key, []);
            groups.get(key).push(event);
        }
        el("routes").hidden = !!track;
        el("inspector").hidden = !track;
        el("sample-controls").hidden = true;
        el("movement-list").replaceChildren();
        el("ids").replaceChildren();
        shown = [];
        for (const [key, list] of [...groups].sort((a, b) => b[1].length - a[1].length)) {
            const btn = document.createElement("button");
            btn.className = "movement-row" + (selection === key ? " is-active" : "");
            const name = document.createElement("span");
            name.textContent = route(list[0]);
            const kind = document.createElement("small");
            kind.textContent = mode(list[0]);
            name.append(kind);
            const count = document.createElement("strong");
            count.textContent = String(list.length);
            btn.append(name, count);
            btn.onclick = () => {
                selection = selection === key ? "" : key;
                flow();
            };
            el("movement-list").append(btn);
            if (selection && key !== selection)
                continue;
            for (const e of list) {
                el("ids").append(trackButton(e, "#" + e.trackId + " " + e.className));
                shown.push(e);
            }
        }
        if (track) {
            picker.replaceChildren(...shown.map((e) => new Option("#" + e.trackId + "  /  " + e.className, String(e.trackId))));
            picker.value = String(track.trackId);
            el("selection").textContent = "Track #" + track.trackId + " / " + track.observations + " observations";
            el("inspect-route").textContent = route(track);
            el("inspect-completion").textContent = "Completed at " + track.completionTimeSeconds.toFixed(3) + " s";
            describeSample();
        }
        else {
            sourceImage();
            el("selection").textContent = shown.length
                ? shown.length + " paths / cyan vehicles, amber pedestrians"
                : "No qualifying paths in this sample";
        }
        drawPaths();
    }
    picker.onchange = () => {
        const e = shown.find((event) => event.trackId === Number(picker.value));
        if (e)
            inspect(e);
    };
    scrubber.oninput = () => {
        describeSample();
        drawPaths();
    };
    el("sample-replay").onclick = () => {
        const sample = track?.samples?.[scrubber.valueAsNumber];
        if (sample)
            seek(sample.index);
    };
    el("close-inspector").onclick = () => {
        track = undefined;
        flow();
    };
    function redraw() {
        if (!el("view-flow").hidden)
            drawPaths();
        chart("trend", ["completed"]);
        chart("speed-series", ["medianSpeed"]);
        chart("occupancy-series", ["active", "moving", "slow"]);
    }
    function show(name) {
        video.pause();
        for (const tab of tabs) {
            const active = tab.dataset.tab === name;
            tab.classList.toggle("is-active", active);
            tab.setAttribute("aria-selected", String(active));
            el("view-" + tab.dataset.tab).hidden = !active;
        }
        if (name === "flow") {
            flow();
            chart("trend", ["completed"]);
        }
        else if (name === "speed" || name === "occupancy")
            redraw();
    }
    function selectMode(name) {
        filter = name;
        track = undefined;
        selection = "";
        for (const btn of modes) {
            btn.classList.toggle("is-active", btn.dataset.mode === filter);
            btn.setAttribute("aria-pressed", String(btn.dataset.mode === filter));
        }
        flow();
    }
    for (const tab of tabs)
        tab.onclick = () => show(tab.dataset.tab);
    for (const btn of modes)
        btn.onclick = () => selectMode(btn.dataset.mode);
    function navigate(name) {
        show(name);
        el("view-" + name).scrollIntoView({ block: "start" });
    }
    let pendingSeek;
    function seek(index) {
        pendingSeek = index;
        navigate("replay");
        applySeek();
    }
    function applySeek() {
        if (pendingSeek === undefined || !Number.isFinite(video.duration) || video.duration <= 0)
            return;
        // The replay contains one video frame per metrics row. Aim inside that
        // frame, even for custom playback FPS, sparse ticks or late source windows.
        video.currentTime = ((pendingSeek + 0.5) * video.duration) / frames.length;
        pendingSeek = undefined;
    }
    let lastFrame = -1;
    function replayClock(time = video.currentTime) {
        if (!Number.isFinite(video.duration) || video.duration <= 0)
            return;
        const i = Math.min(frames.length - 1, Math.floor((time * frames.length) / video.duration + 1e-6));
        if (i === lastFrame)
            return;
        lastFrame = i;
        const f = frames[i];
        el("clock").textContent = [
            timestamp(f),
            f.active + " active",
            f.slow + " slow",
            f.moving + " moving",
            f.completed + " movements",
        ].join(" / ");
        const completed = completions.get(i) ?? [];
        el("replay-events").replaceChildren(...completed.map((e) => trackButton(e, "#" + e.trackId + " " + route(e))));
    }
    el("open-ledger").onclick = () => navigate("evidence");
    for (const e of events) {
        const row = document.createElement("tr");
        for (const value of [
            "",
            e.className,
            route(e),
            e.completionTimeSeconds + "s",
            e.medianSpeedKmh + " km/h",
            e.observations,
        ]) {
            row.insertCell().textContent = String(value);
        }
        row.cells[0].append(trackButton(e, "#" + e.trackId));
        const open = () => (meta.replay ? seek(completionIndex(e)) : inspect(e));
        if (meta.replay) {
            const jump = document.createElement("button");
            jump.className = "track-button";
            jump.textContent = e.completionTimeSeconds + "s";
            jump.setAttribute("aria-label", "Replay movement " + e.trackId + " at " + jump.textContent);
            jump.onclick = open;
            row.cells[3].replaceChildren(jump);
        }
        row.onclick = (event) => {
            if (!event.target.closest("button"))
                open();
        };
        el("evidence-body").append(row);
    }
    if (!events.length)
        el("evidence-body").innerHTML = '<tr><td colspan="6">No qualifying movements</td></tr>';
    if (meta.replay) {
        document.querySelector('[data-tab="replay"]').hidden = false;
        video.onloadedmetadata = () => {
            applySeek();
            replayClock();
        };
        video.onseeked = () => replayClock();
        if (typeof video.requestVideoFrameCallback === "function") {
            // timeupdate can skip a completion entirely even at five frames per second.
            const presented = (_, frame) => {
                if (!video.seeking)
                    replayClock(frame.mediaTime);
                video.requestVideoFrameCallback(presented);
            };
            video.requestVideoFrameCallback(presented);
        }
        else
            video.ontimeupdate = () => replayClock();
        video.onerror = () => {
            el("clock").textContent = "Replay unavailable in this browser.";
        };
        video.src = "assets/pulse.mp4";
    }
    window.addEventListener("resize", redraw);
    selectMode("all");
    show("flow");
}
