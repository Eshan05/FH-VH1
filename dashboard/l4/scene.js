"use strict";
const mapCanvas = el('map');
const sourceCanvas = el('camera');
const targets = { map: [], camera: [] };
const view = { zoom: 1, x: 0, y: 0 };
const centerOf = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const font = (size, weight = 600) => weight + ' ' + size + 'px "Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif';
function frameOf(id) {
    const { ctx, w, h } = surface(id);
    const map = id === 'map';
    const height = map ? road.height : road.cameraHeight;
    const ratio = Math.min(w / road.width, h / height) * (map ? view.zoom : 1);
    const x = (w - ratio * road.width) / 2 + (map ? view.x : 0);
    const y = (h - ratio * height) / 2 + (map ? view.y : 0);
    ctx.fillStyle = map ? '#111517' : '#0b1012';
    ctx.fillRect(0, 0, w, h);
    if (!map || layers.aerial) {
        ctx.drawImage(pair, 0, map ? 0 : road.height, road.width, height, x, y, road.width * ratio, height * ratio);
    }
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    targets[id] = [];
    return { ctx, w, h, x, y, ratio };
}
function path(ctx, points, close = false) {
    ctx.beginPath();
    for (const [x, y] of points)
        ctx.lineTo(x, y);
    if (close)
        ctx.closePath();
}
function stroke(ctx, color, width, dash = []) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
}
function circle(ctx, p, radius, fill, edge) {
    ctx.beginPath();
    ctx.arc(p[0], p[1], radius, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    if (edge)
        stroke(ctx, edge, 1.6);
}
// Greedy label placement. Reserve space for actual controls and high-priority
// observations before adding optional labels in busy approaches.
class Labels {
    plot;
    compact;
    reserved = [];
    constructor(plot, compact, nodes) {
        this.plot = plot;
        this.compact = compact;
        const base = plot.ctx.canvas.getBoundingClientRect();
        for (const element of document.querySelectorAll(nodes)) {
            const r = element.getBoundingClientRect();
            if (r.width && r.height)
                this.reserved.push([r.left - base.left, r.top - base.top, r.right - base.left, r.bottom - base.top]);
        }
    }
    draw(p, text, color, offset = 12, primary = false) {
        const { ctx, w, h } = this.plot;
        if (p[0] < 0 || p[1] < 0 || p[0] > w || p[1] > h)
            return;
        const small = this.compact || !primary;
        ctx.font = font(small ? 11 : 13);
        const width = Math.ceil(ctx.measureText(text).width) + (small ? 12 : 18);
        const height = small ? 20 : 27;
        for (const sign of [-1, 1]) {
            const x = clamp(p[0] - width / 2, 5, w - width - 5);
            const y = p[1] + (sign === -1 ? -offset - height : offset);
            if (y < 4 || y + height > h - 4 ||
                this.reserved.some(([l, t, r, b]) => x - 3 < r && x + width + 3 > l && y - 3 < b && y + height + 3 > t))
                continue;
            this.reserved.push([x, y, x + width, y + height]);
            if (offset > 16) {
                path(ctx, [[p[0], p[1] + sign * 9], [p[0], p[1] + sign * offset]]);
                stroke(ctx, color, 1.1);
            }
            ctx.beginPath();
            ctx.roundRect(x, y, width, height, 4);
            ctx.fillStyle = primary ? color : '#0d161af2';
            ctx.fill();
            if (!primary)
                stroke(ctx, color + '60', 1);
            ctx.fillStyle = primary ? palette.ink : color;
            ctx.textBaseline = 'middle';
            ctx.textAlign = 'center';
            ctx.fillText(text, x + width / 2, y + height / 2);
            return;
        }
    }
}
function drawStreets(plot, to, scale) {
    const { ctx, w, h } = plot;
    const [ox, oy] = to([0, 0]);
    const step = scale * (scale < 3 ? 50 : scale > 16 ? 5 : 20);
    ctx.beginPath();
    for (let x = ox % step; x < w; x += step) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
    }
    for (let y = oy % step; y < h; y += step) {
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
    }
    stroke(ctx, layers.aerial ? '#d4f2f511' : '#d4f2f516', 1);
    if (!layers.bands)
        return;
    for (const ring of [...Object.values(road.corridors), road.core]) {
        path(ctx, ring.map(to), true);
        ctx.fillStyle = layers.aerial ? '#0c171d55' : '#253138';
        ctx.fill();
        stroke(ctx, layers.aerial ? '#d8eeffa1' : '#91a3af', 1.2);
    }
    const selected = state.tab === 'inspect' ? currentHit()?.sample.band : null;
    road.bands.forEach((band, i) => {
        const highlighted = state.band === i || (state.band < 0 && band.name === selected);
        path(ctx, band.ring.map(to), true);
        if (highlighted) {
            ctx.fillStyle = '#adfaf451';
            ctx.fill();
            stroke(ctx, '#c9fff6', 1.5);
        }
        else {
            stroke(ctx, '#ecfbff73', 0.9, [5, 5]);
        }
        if (!layers.aerial || highlighted) {
            const axis = band.axis.map(to);
            path(ctx, axis);
            stroke(ctx, highlighted ? '#ccfff4bb' : '#ffffff50', 1, [3, 6]);
        }
    });
}
// A missing sample or a new road piece breaks the line, even for the same ID.
function observedPath(ctx, to, samples, start, end) {
    ctx.beginPath();
    for (let i = start; i <= end; i++) {
        const s = samples[i], p = to(s.point);
        if (i === start || s.piece !== samples[i - 1].piece || s.index !== samples[i - 1].index + 1)
            ctx.moveTo(...p);
        else
            ctx.lineTo(...p);
    }
}
function drawPreview(ctx, to) {
    const group = state.preview;
    const show = group && layers.paths && (group.byMap || layers.other);
    el('route-context').hidden = !show;
    if (!group || !show)
        return;
    setText('route-context', group.trips.length + (group.byMap ? ' map path' : ' sector path') +
        (group.trips.length === 1 ? '' : 's') +
        dot + 'Full recording');
    const color = group.byMap ? palette.mint : palette.sky;
    ctx.globalAlpha = Math.max(0.1, 0.9 / Math.sqrt(Math.max(1, group.trips.length)));
    for (const trip of group.trips) {
        observedPath(ctx, to, trip.samples, 0, trip.samples.length - 1);
        stroke(ctx, color, 2, group.byMap ? [] : [3, 3]);
    }
    ctx.globalAlpha = 1;
}
function paintTrail(ctx, to, h, selected, compact) {
    if (!layers.paths || state.preview)
        return;
    const { trip, offset } = h;
    const focus = selected || state.hovered === trip;
    const color = focus ? palette.white : trip.journey ? palette.mint : palette.sky;
    const recorded = trip.samples;
    const trace = (start, end, alpha, width, dashed) => {
        if (start >= end)
            return;
        observedPath(ctx, to, recorded, start, end);
        const pattern = dashed ? [5, 5] : trip.journey ? [] : [2, 3];
        if (focus)
            stroke(ctx, '#11191a99', width + 2.5, pattern);
        stroke(ctx, color + alpha, width, pattern);
    };
    if (focus) {
        trace(offset, recorded.length - 1, 'ba', compact ? 1.4 : 2, true);
        trace(0, offset, 'ff', compact ? 2 : 3, false);
    }
    else {
        const tail = Math.max(0, offset - Math.round(3.5 * road.fps));
        if (trip.journey)
            trace(0, tail, '40', compact ? 0.7 : 1.15, false);
        trace(tail, offset, trip.journey ? 'da' : 'a0', compact ? 1.25 : 2, false);
    }
}
function textFor(hit, compact) {
    const id = '#' + hit.trip.trackId;
    const speed = numeric(hit.sample.speedKmh) + ' km/h';
    if (hit.trip === state.trip || hit.trip === state.hovered) {
        return compact ? id : id + dot + userClass(hit.trip.className) + dot + speed;
    }
    return [layers.labels ? id : '', layers.speed ? speed : ''].filter(Boolean).join(dot);
}
function drawMap(active, tick) {
    const plot = frameOf('map');
    const { ctx, w, h, ratio } = plot;
    const compact = w < 560;
    const scale = ratio * road.scale;
    const to = ([e, n]) => [plot.x + ratio * road.left + e * scale,
        plot.y + ratio * road.top - n * scale];
    drawStreets(plot, to, scale);
    drawPreview(ctx, to);
    const metres = [100, 50, 20, 10, 5, 2, 1].find(m => m * scale <= (compact ? 62 : 100)) ?? 1;
    el('scale').style.width = (metres * scale) + 'px';
    setText('scale', metres + ' m');
    if (layers.context) {
        for (const b of tick.context)
            circle(ctx, to([b[4], b[5]]), compact ? 1.4 : 2.2, '#dbe8f08c');
    }
    if (layers.queues) {
        for (const span of tick.spans) {
            path(ctx, span.points.map(to));
            stroke(ctx, '#312215aa', clamp(3.8 * scale, 8, 38));
            stroke(ctx, '#ffac2b75', clamp(3.4 * scale, 6, 34));
            stroke(ctx, palette.amber, compact ? 1.6 : 2.5);
        }
        for (const q of tick.queued)
            circle(ctx, to(q.point), compact ? 2.6 : 4, palette.amber, '#332312');
    }
    for (const hit of active)
        paintTrail(ctx, to, hit, hit.trip === state.trip, compact);
    const labels = new Labels(plot, compact, '#map-pane .zoom, #map-pane .north, #map-pane #swap, #map-pane #layers, #key, #route-context, .measure');
    for (const hit of active) {
        const point = to(hit.sample.point);
        const [x, y] = point;
        const selected = hit.trip === state.trip, focus = selected || hit.trip === state.hovered;
        const r = (compact ? 3 : 4.4) + (focus ? 1.5 : 0);
        if (focus) {
            circle(ctx, point, r + 6, '#09171baf', palette.white);
            if (hit.sample.heading != null) {
                ctx.save();
                ctx.translate(x, y);
                ctx.rotate(hit.sample.heading * Math.PI / 180);
                path(ctx, [[-4, -r - 7], [0, -r - 14], [4, -r - 7]], true);
                ctx.fillStyle = palette.white;
                ctx.fill();
                ctx.restore();
            }
        }
        circle(ctx, point, r, hitColor(hit), palette.ink);
        targets.map.push({ x, y, radius: Math.max(r + 5, 10), trip: hit.trip });
    }
    // Reserve the selected label before network annotations and other IDs.
    const label = (hit, main) => {
        const text = textFor(hit, compact);
        if (text)
            labels.draw(to(hit.sample.point), text, main ? palette.white : hitColor(hit), main ? 28 : 9, main);
    };
    if (state.band >= 0 && layers.bands) {
        const i = state.band, band = road.bands[i];
        const [n, speed] = sectionValues(i);
        const info = n + (period.value === 'all' ? ' IDs' : ' now') +
            (speed == null ? '' : dot + numeric(speed) + ' km/h');
        const position = centerOf(band.axis[0], band.axis[band.axis.length - 1]);
        labels.draw(to(position), info, palette.mint, compact ? 17 : 33, true);
    }
    for (const hit of active.filter(h => h.trip === state.trip || h.trip === state.hovered))
        label(hit, true);
    if (layers.queues) {
        for (const span of tick.spans) {
            const p = to(centerOf(span.points[0], span.points[span.points.length - 1]));
            labels.draw(p, numeric(span.length) + ' m', palette.amber, compact ? 14 : 30, true);
        }
    }
    if (layers.bands) {
        for (const arm of Object.values(road.arms)) {
            const a = road.corridors[arm.inbound], b = road.corridors[arm.outbound];
            const end = to(centerOf(centerOf(a[0], a[1]), centerOf(b[2], b[3])));
            labels.draw(end, arm.name, '#e5eff4', compact ? 12 : 24);
        }
    }
    if (!state.swapped && (layers.labels || layers.speed)) {
        for (const hit of active) {
            if (hit.trip !== state.trip && hit.trip !== state.hovered)
                label(hit, false);
        }
    }
}
function drawCamera(active, tick) {
    const plot = frameOf('camera');
    const { ctx, w, ratio } = plot;
    const compact = w < 560;
    const sx = road.width / meta.imageWidth * ratio;
    const sy = road.cameraHeight / meta.imageHeight * ratio;
    const labels = new Labels(plot, compact, '#camera-pane #swap, #camera-pane #layers, .source-tag');
    if (layers.context) {
        ctx.beginPath();
        for (const [l, t, r, b] of tick.context) {
            ctx.rect(plot.x + l * sx, plot.y + t * sy, (r - l) * sx, (b - t) * sy);
        }
        stroke(ctx, '#f2f7ff7a', 1);
    }
    // A waiting road user need not have completed a movement. These boxes
    // carry the queue layer but never become inspector hit targets.
    if (layers.queues && layers.boxes) {
        for (const q of tick.queued) {
            const [l, t, r, b] = q.box;
            ctx.beginPath();
            ctx.roundRect(plot.x + l * sx, plot.y + t * sy, (r - l) * sx, (b - t) * sy, 2);
            stroke(ctx, '#312215aa', compact ? 2.5 : 4);
            stroke(ctx, palette.amber, compact ? 1.45 : 2);
        }
    }
    for (const h of active) {
        const [l, t, r, b] = h.sample.box;
        const x = plot.x + sx * (l + r) / 2, y = plot.y + sy * (t + b) / 2;
        const focus = h.trip === state.trip || h.trip === state.hovered;
        const width = Math.max(5, (r - l) * sx) + (focus ? 8 : 0);
        const height = Math.max(5, (b - t) * sy) + (focus ? 8 : 0);
        targets.camera.push({ x, y, radius: Math.max(9, Math.max(width, height) / 2), trip: h.trip });
        if (!layers.boxes && !focus)
            continue;
        if (layers.queues && h.sample.queue.region && !focus)
            continue;
        ctx.beginPath();
        ctx.roundRect(x - width / 2, y - height / 2, width, height, 2);
        stroke(ctx, focus ? '#0c1113ef' : '#0b141880', focus ? 5 : 2.4);
        stroke(ctx, focus ? palette.white : hitColor(h), focus ? 2.5 : compact ? 1 : 1.6);
    }
    for (const h of [...active].reverse()) {
        const text = textFor(h, compact);
        if (!text)
            continue;
        const focus = h.trip === state.trip || h.trip === state.hovered;
        if (!state.swapped && !focus)
            continue;
        const [l, t, r, b] = h.sample.box;
        const p = [plot.x + sx * (l + r) / 2, plot.y + sy * (t + b) / 2];
        labels.draw(p, text, focus ? palette.white : hitColor(h), (b - t) * sy / 2 + (focus ? 13 : 4), focus);
    }
}
function drawCrop(s) {
    const crop = el('crop');
    const ctx = crop.getContext('2d');
    ctx.clearRect(0, 0, crop.width, crop.height);
    if (!s)
        return;
    const [l, t, r, b] = s.box;
    const sx = road.width / meta.imageWidth, sy = road.cameraHeight / meta.imageHeight;
    const aspect = crop.width / crop.height;
    const width = Math.min(road.width, road.cameraHeight * aspect, Math.max((r - l) * sx, (b - t) * sy * aspect, 16) * 1.22);
    const height = width / aspect;
    const left = clamp((l + r) * sx / 2 - width / 2, 0, road.width - width);
    const top = clamp((t + b) * sy / 2 - height / 2, 0, road.cameraHeight - height);
    ctx.drawImage(pair, left, road.height + top, width, height, 0, 0, crop.width, crop.height);
}
function renderScene() {
    if (!ready)
        return;
    const order = (h) => h.trip === state.trip ? 2 : h.trip === state.hovered ? 1 : 0;
    const active = hits[state.index].filter(h => shown(h.trip) &&
        (!state.preview || state.preview.trips.includes(h.trip))).sort((a, b) => order(a) - order(b));
    drawMap(active, ticks[state.index]);
    drawCamera(active, ticks[state.index]);
    drawCrop(currentHit()?.sample);
}
function limitView() {
    const { clientWidth: w, clientHeight: h } = mapCanvas;
    const ratio = Math.min(w / road.width, h / road.height);
    const dx = Math.max(0, (view.zoom * road.width * ratio - w) / 2);
    const dy = Math.max(0, (view.zoom * road.height * ratio - h) / 2);
    view.x = clamp(view.x, -dx, dx);
    view.y = clamp(view.y, -dy, dy);
    mapCanvas.classList.toggle('zoomed', view.zoom > 1);
    el('minus').disabled = view.zoom <= 1;
    el('plus').disabled = view.zoom >= 6;
}
function zoomAt(zoom, x = 0, y = 0) {
    const target = clamp(zoom, 1, 6);
    view.x = x - (x - view.x) * target / view.zoom;
    view.y = y - (y - view.y) * target / view.zoom;
    view.zoom = target;
    limitView();
    renderScene();
}
function bindScene() {
    el('fit').onclick = () => zoomAt(1);
    el('plus').onclick = () => zoomAt(view.zoom * 1.4);
    el('minus').onclick = () => zoomAt(view.zoom / 1.4);
    mapCanvas.onwheel = e => {
        if (e.ctrlKey)
            return;
        e.preventDefault();
        zoomAt(view.zoom * Math.exp(-e.deltaY * 0.002), e.offsetX - mapCanvas.clientWidth / 2, e.offsetY - mapCanvas.clientHeight / 2);
    };
    mapCanvas.ondblclick = e => zoomAt(view.zoom * 1.7, e.offsetX - mapCanvas.clientWidth / 2, e.offsetY - mapCanvas.clientHeight / 2);
    mapCanvas.onkeydown = e => {
        if (e.key === '+' || e.key === '=')
            zoomAt(view.zoom * 1.4);
        if (e.key === '-')
            zoomAt(view.zoom / 1.4);
        if (e.key === '0')
            zoomAt(1);
    };
    for (const id of ['map', 'camera']) {
        const node = el(id);
        let anchor = null;
        const nearest = (e) => {
            let trip = null, best = Infinity;
            for (const hit of targets[id]) {
                const d = Math.hypot(e.offsetX - hit.x, e.offsetY - hit.y);
                if (d < hit.radius + (e.pointerType === 'touch' ? 7 : 0) && d < best) {
                    best = d;
                    trip = hit.trip;
                }
            }
            return trip;
        };
        const hover = (trip) => {
            node.style.cursor = trip ? 'pointer' : id === 'map' && view.zoom > 1 ? 'grab' : 'default';
            if (state.hovered !== trip) {
                state.hovered = trip;
                renderScene();
            }
        };
        node.onpointerdown = e => {
            if (!e.isPrimary || e.button !== 0)
                return;
            node.setPointerCapture(e.pointerId);
            anchor = { id: e.pointerId, x: e.clientX, y: e.clientY, dx: view.x, dy: view.y, drag: false };
        };
        node.onpointermove = e => {
            if (!anchor) {
                if (e.pointerType !== 'touch')
                    hover(nearest(e));
                return;
            }
            if (e.pointerId !== anchor.id)
                return;
            const dx = e.clientX - anchor.x, dy = e.clientY - anchor.y;
            if (Math.hypot(dx, dy) > 4)
                anchor.drag = true;
            if (id === 'map' && anchor.drag && view.zoom > 1) {
                state.hovered = null;
                node.style.cursor = 'grabbing';
                view.x = anchor.dx + dx;
                view.y = anchor.dy + dy;
                limitView();
                renderScene();
            }
        };
        node.onpointerup = e => {
            if (anchor?.id !== e.pointerId)
                return;
            const found = !anchor.drag && nearest(e);
            anchor = null;
            hover(null);
            if (found)
                selectTrip(found, state.index);
        };
        node.onpointercancel = () => { anchor = null; hover(null); };
        node.onpointerleave = () => { if (!anchor)
            hover(null); };
    }
}
