// Classic scripts let private replays run directly from disk.
type XY = [number, number];
type Box = [number, number, number, number];
type Observation = {
  index: number; point: XY; box: Box; piece: number;
  speedKmh: number; heading: number | null; acceleration: number;
  detector: string; confidence: number; tracker: string; display: string;
  basis: string; sizeProxy: number | null;
  arm: string; direction: string; approach: string; band: string;
  lat: number; lon: number;
  queue: { region: string; arrival: string; extension: string };
};
type Route = { origin: string; destination: string };
type Trip = Route & {
  trackId: number; className: string; medianSpeedKmh: number;
  completion: number; journey: Route | null; samples: Observation[];
  colour?: { vote: string; crops: { file: string; colour: string; index: number }[] };
};
type Span = { region: string; members: number[]; length: number; points: XY[] };
type Tick = {
  sourceTime: number; sourceFrame: number; active: number; moving: number;
  slow: number; medianSpeed: number | null; completed: number;
  queued: { id: number; region: string; point: XY; box: Box }[];
  spans: Span[]; bands: Record<number, [number, number | null]>;
  context: [...Box, number, number][];
};
type Band = {
  name: string; region: string; ring: XY[]; axis: XY[];
  observed: number; median: number | null;
};
type Recording = {
  meta: { title: string; location: string; imageWidth: number; imageHeight: number;
    slowKmh: number; mappedCount: number; networkCount: number };
  kpis: { vehicleMovements: number; pedestrianCrossings: number };
  events: Trip[]; frameSeries: Tick[];
  map: {
    width: number; height: number; cameraHeight: number; fps: number;
    left: number; top: number; scale: number;
    arms: Record<string, { name: string; inbound: string; outbound: string }>;
    corridors: Record<string, XY[]>; core: XY[]; bands: Band[];
  };
};
interface Window { PULSE_DATA: Recording }
type Hit = { trip: Trip; sample: Observation; offset: number };
type TabName = 'inspect' | 'traffic' | 'movements';
type Mode = 'flow' | 'roads' | 'queues';

function el<T extends HTMLElement = HTMLElement>(id: string) {
  return document.getElementById(id) as T;
}
function setText(id: string, value: string | number) {
  const node = el(id);
  if (node.textContent !== String(value)) node.textContent = String(value);
}
const dash = '\u2014';
const arrow = ' \u2192 ';
const dot = ' \u00b7 ';
const degree = '\u00b0';
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(v, lo));
const numeric = (v: number | null | undefined, places = 1) => v == null ? dash : v.toFixed(places);
const pad = (n: number) => String(n).padStart(2, '0');
function stamp(seconds: number, precise = true) {
  const value = Math.round(seconds * 100);
  return pad(Math.floor(value / 6000)) + ':' + pad(Math.floor(value / 100) % 60)
    + (precise ? '.' + pad(value % 100) : '');
}
function titleCase(s: string) {
  return s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();
}
const userClass = (s: string) => s === 'person' ? 'Pedestrian' : titleCase(s);
const sectorName = (s: string) => s.split(' ').map(titleCase).join(' ');
const sectorRoute = (t: Trip) => sectorName(t.origin) + arrow + sectorName(t.destination);
const firstOf = (t: Trip) => t.samples[0].index;
const lastOf = (t: Trip) => t.samples[t.samples.length - 1].index;
const queuedIn = (t: Trip) => t.samples.some(s => !!s.queue.region);

function fail(message: string) {
  el('loading').hidden = true;
  setText('error', message);
  el('error').hidden = false;
}
if (!window.PULSE_DATA?.frameSeries?.length) {
  fail('Missing recording data. Keep data.js beside the replay.');
  throw Error('Empty recording');
}
const { meta, map: road, events: trips, frameSeries: ticks, kpis } = window.PULSE_DATA;
const atTime = (i: number) => stamp(ticks[i].sourceTime);
const armName = (arm: string) => road.arms[arm]?.name ?? titleCase(arm);
const mapRoute = (t: Trip) => t.journey ?
  armName(t.journey.origin) + arrow + armName(t.journey.destination) : '';
function regionName(region: string) {
  for (const arm of Object.values(road.arms)) {
    if (arm.inbound === region) return arm.name + ' inbound';
    if (arm.outbound === region) return arm.name + ' outbound';
  }
  return region;
}
function explain(reason: string) {
  if (!reason) return dash;
  const [region, detail] = reason.split(': ');
  return detail ? regionName(region) + ': ' + detail : titleCase(reason);
}
function bandName(b: Band) {
  const parts = b.name.split('/');
  const section: Record<string, string> = {
    paint1: 'Marked', cap2: 'End section', stream1: 'Stream', side1: 'Road half',
  };
  if (!section[parts[1]]) return b.name;
  return section[parts[1]] + dot + (parts[2] === 'median' ? 'median' : 'outer');
}
function peakIndex(values: number[]) {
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
const hits: Hit[][] = ticks.map(() => []);
for (const trip of trips) {
  trip.samples.forEach((sample, offset) => hits[sample.index].push({ trip, sample, offset }));
}

// Open at a real, observed example that exposes all four layers when possible.
function initialSelection(): { trip: Trip | null; index: number } {
  let trip = trips.find(t => t.journey) ?? trips[0] ?? null;
  let choices: Observation[] = [];
  for (const t of trips) {
    if (!t.journey) continue;
    const evidence = t.samples.filter(s => s.queue.region &&
      ticks[s.index].spans.some(g => g.members.includes(t.trackId)));
    if (evidence.length > choices.length) {
      choices = evidence;
      trip = t;
    }
  }
  if (!choices.length && trip) choices = trip.samples;
  return { trip, index: choices[Math.floor(choices.length / 2)]?.index ?? 0 };
}
const state = {
  ...initialSelection(), tab: 'inspect' as TabName, mode: 'flow' as Mode,
  band: -1, swapped: false, hovered: null as Trip | null,
  preview: null as { trips: Trip[]; byMap: boolean } | null,
};
const currentHit = () => hits[state.index].find(h => h.trip === state.trip);
const activeSpan = (hit: Hit) => ticks[hit.sample.index].spans.find(
  span => span.region === hit.sample.queue.region && span.members.includes(hit.trip.trackId));

const palette = {
  mint: '#62f1c1', sky: '#93c9ff', amber: '#ffbf52', dim: '#8f9da4',
  ink: '#101719', white: '#ffffff', muted: '#b5c4cc', grid: '#344044',
};
const layers: Record<string, boolean> = {};
for (const control of document.querySelectorAll<HTMLInputElement>('[data-layer]')) {
  layers[control.dataset.layer!] = control.checked;
}
function shown(t: Trip) {
  return !!t.journey || layers.other || (state.tab === 'inspect' && t === state.trip);
}
function hitColor(h: Hit) {
  if (layers.queues && h.sample.queue.region) return palette.amber;
  return h.trip.journey ? palette.mint : palette.sky;
}
const film = el<HTMLVideoElement>('film');
// One frozen pair feeds the map, source view and crop, even during random seeks.
const pair = document.createElement('canvas');
pair.width = road.width;
pair.height = road.height + road.cameraHeight;
const paired = pair.getContext('2d', { alpha: false })!;
let ready = false;
function surface(id: string) {
  const c = el<HTMLCanvasElement>(id);
  const w = c.clientWidth, h = c.clientHeight;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const width = Math.round(w * dpr), height = Math.round(h * dpr);
  if (c.width !== width || c.height !== height) {
    c.width = width;
    c.height = height;
  }
  const ctx = c.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
