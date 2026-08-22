"use strict";
function el(id) {
    return document.getElementById(id);
}
function setText(id, value) {
    const node = el(id);
    if (node.textContent !== String(value))
        node.textContent = String(value);
}
const dash = '\u2014';
const arrow = ' \u2192 ';
const dot = ' \u00b7 ';
const degree = '\u00b0';
const clamp = (v, lo, hi) => Math.min(hi, Math.max(v, lo));
const numeric = (v, places = 1) => v == null ? dash : v.toFixed(places);
const pad = (n) => String(n).padStart(2, '0');
function stamp(seconds, precise = true) {
    const value = Math.round(seconds * 100);
    return pad(Math.floor(value / 6000)) + ':' + pad(Math.floor(value / 100) % 60)
        + (precise ? '.' + pad(value % 100) : '');
}
function titleCase(s) {
    return s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();
}
const userClass = (s) => s === 'person' ? 'Pedestrian' : titleCase(s);
const sectorName = (s) => s.split(' ').map(titleCase).join(' ');
const sectorRoute = (t) => sectorName(t.origin) + arrow + sectorName(t.destination);
const firstOf = (t) => t.samples[0].index;
const lastOf = (t) => t.samples[t.samples.length - 1].index;
const queuedIn = (t) => t.samples.some(s => !!s.queue.region);
function fail(message) {
    el('loading').hidden = true;
    setText('error', message);
    el('error').hidden = false;
}
if (!window.PULSE_DATA?.frameSeries?.length) {
    fail('Missing recording data. Keep data.js beside the replay.');
    throw Error('Empty recording');
}
const { meta, map: road, events: trips, frameSeries: ticks, kpis } = window.PULSE_DATA;
const atTime = (i) => stamp(ticks[i].sourceTime);
const armName = (arm) => road.arms[arm]?.name ?? titleCase(arm);
const mapRoute = (t) => t.journey ?
    armName(t.journey.origin) + arrow + armName(t.journey.destination) : '';
function regionName(region) {
    for (const arm of Object.values(road.arms)) {
        if (arm.inbound === region)
            return arm.name + ' inbound';
        if (arm.outbound === region)
            return arm.name + ' outbound';
    }
    return region;
}
function explain(reason) {
    if (!reason)
        return dash;
    const [region, detail] = reason.split(': ');
    return detail ? regionName(region) + ': ' + detail : titleCase(reason);
}
function bandName(b) {
    const parts = b.name.split('/');
    const section = {
        paint1: 'Marked', cap2: 'End section', stream1: 'Stream', side1: 'Road half',
    };
    if (!section[parts[1]])
        return b.name;
    return section[parts[1]] + dot + (parts[2] === 'median' ? 'median' : 'outer');
}
function peakIndex(values) {
    return values.reduce((best, v, i) => v > values[best] ? i : best, 0);
}
const timeline = {
    active: ticks.map(f => f.active),
    slow: ticks.map(f => f.slow),
    counts: ticks.map(f => f.queued.length),
    lengths: ticks.map(f => Math.max(0, ...f.spans.map(s => s.length))),
};
const peakSpan = peakIndex(timeline.lengths);
const peakCount = peakIndex(timeline.counts);
const hits = ticks.map(() => []);
for (const trip of trips) {
    trip.samples.forEach((sample, offset) => hits[sample.index].push({ trip, sample, offset }));
}
// Open at a real, observed example that exposes all four layers when possible.
function initialSelection() {
    let trip = trips.find(t => t.journey) ?? trips[0] ?? null;
    let choices = [];
    for (const t of trips) {
        if (!t.journey)
            continue;
        const evidence = t.samples.filter(s => s.queue.region &&
            ticks[s.index].spans.some(g => g.members.includes(t.trackId)));
        if (evidence.length > choices.length) {
            choices = evidence;
            trip = t;
        }
    }
    if (!choices.length && trip)
        choices = trip.samples;
    return { trip, index: choices[Math.floor(choices.length / 2)]?.index ?? 0 };
}
const state = {
    ...initialSelection(), tab: 'inspect', mode: 'flow',
    band: -1, swapped: false, hovered: null,
    preview: null,
};
const currentHit = () => hits[state.index].find(h => h.trip === state.trip);
const activeSpan = (hit) => ticks[hit.sample.index].spans.find(span => span.region === hit.sample.queue.region && span.members.includes(hit.trip.trackId));
const palette = {
    mint: '#62f1c1', sky: '#93c9ff', amber: '#ffbf52', dim: '#8f9da4',
    ink: '#101719', white: '#ffffff', muted: '#b5c4cc', grid: '#344044',
};
const layers = {};
for (const control of document.querySelectorAll('[data-layer]')) {
    layers[control.dataset.layer] = control.checked;
}
function shown(t) {
    return !!t.journey || layers.other || (state.tab === 'inspect' && t === state.trip);
}
function hitColor(h) {
    if (layers.queues && h.sample.queue.region)
        return palette.amber;
    return h.trip.journey ? palette.mint : palette.sky;
}
const film = el('film');
// One frozen pair feeds the map, source view and crop, even during random seeks.
const pair = document.createElement('canvas');
pair.width = road.width;
pair.height = road.height + road.cameraHeight;
const paired = pair.getContext('2d', { alpha: false });
let ready = false;
function surface(id) {
    const c = el(id);
    const w = c.clientWidth, h = c.clientHeight;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const width = Math.round(w * dpr), height = Math.round(h * dpr);
    if (c.width !== width || c.height !== height) {
        c.width = width;
        c.height = height;
    }
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
}
