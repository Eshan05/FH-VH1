"use strict";
function element(tag, value = '', cls = '') {
    const item = document.createElement(tag);
    if (value)
        item.textContent = value;
    if (cls)
        item.className = cls;
    return item;
}
function action(run, label = '', cls = '') {
    const button = element('button', label, cls);
    button.onclick = run;
    return button;
}
function press(node, active) {
    node.setAttribute('aria-pressed', String(active));
}
function range(id, end, value, label) {
    const slider = el(id);
    slider.max = String(Math.max(0, end));
    slider.value = String(value);
    slider.setAttribute('aria-valuetext', label);
}
function plotChart(id, series, cursor, trip) {
    const { w, h, ctx } = surface(id);
    if (!w || !h)
        return;
    const count = series[0][0].length;
    const high = series.reduce((m, [values]) => values.reduce((a, b) => Math.max(a, b), m), 1);
    const x = (i) => 2 + i / Math.max(count - 1, 1) * (w - 4);
    const y = (v) => h - 4 - (h - 11) * v / high;
    if (trip) {
        ctx.fillStyle = '#ffbc502b';
        for (let i = 0; i < count; i++) {
            if (!trip.samples[i].queue.region)
                continue;
            const start = x(i - 0.5);
            while (i + 1 < count && trip.samples[i + 1].queue.region)
                i++;
            ctx.fillRect(start, 0, x(i + 0.5) - start, h);
        }
    }
    path(ctx, [[0, y(0)], [w, y(0)]]);
    stroke(ctx, '#3b484d', 1);
    path(ctx, [[0, y(high / 2)], [w, y(high / 2)]]);
    stroke(ctx, '#344046', 1, [3, 5]);
    for (const [values, color] of series) {
        ctx.beginPath();
        for (let i = 0; i < values.length; i++)
            ctx.lineTo(x(i), y(values[i]));
        stroke(ctx, color, id === 'volume' ? 1.25 : 1.65);
        ctx.lineTo(x(count - 1), y(0));
        ctx.lineTo(x(0), y(0));
        ctx.fillStyle = color + '25';
        ctx.fill();
    }
    if (cursor >= 0 && cursor < count) {
        const line = x(cursor);
        path(ctx, [[line, 1], [line, h - 1]]);
        stroke(ctx, palette.white, 1.5);
        circle(ctx, [line, y(series[0][0][cursor])], 3.6, palette.white, palette.ink);
    }
}
function renderTimeline() {
    const index = state.index, tick = ticks[index];
    setText('users', tick.active);
    setText('median', numeric(tick.moving ? tick.medianSpeed : null));
    setText('queued', tick.queued.length);
    setText('longest', numeric(tick.spans.length ? timeline.lengths[index] : null));
    setText('clock', atTime(index));
    setText('source-frame', 'F' + tick.sourceFrame);
    range('seek', ticks.length - 1, index, atTime(index));
    el('back').disabled = index === 0;
    el('forward').disabled = index === ticks.length - 1;
    plotChart('volume', [[timeline.active, palette.mint], [timeline.counts, palette.amber]], index);
}
let cropOwner = null;
function showColours(trip) {
    if (cropOwner === trip)
        return;
    cropOwner = trip;
    const colour = trip.colour;
    el('colours').hidden = !colour;
    el('crops').replaceChildren();
    if (!colour)
        return;
    const mixed = colour.crops.some(c => c.colour !== colour.vote);
    setText('colour', titleCase(colour.vote) + (mixed ? dot + 'Mixed votes' : ''));
    for (const crop of colour.crops) {
        const button = action(() => seek(crop.index));
        const image = element('img');
        image.src = crop.file;
        image.alt = 'Crop at frame ' + ticks[crop.index].sourceFrame + ': ' + crop.colour;
        button.title = image.alt;
        button.append(image, element('small', atTime(crop.index)));
        el('crops').append(button);
    }
}
function showDetails() {
    const trip = state.trip;
    if (!trip)
        return;
    const hit = currentHit(), s = hit?.sample;
    const queued = !!s?.queue.region;
    const span = hit && activeSpan(hit);
    setText('subject', userClass(trip.className) + ' #' + trip.trackId);
    el('status').className = queued ? 'waiting' : trip.journey ? 'mapped' : 'unmapped';
    setText('status', (trip.journey ? 'Mapped journey' : 'Sector only') + (queued ? dot + 'Queued' : ''));
    el('outside').hidden = !!s;
    el('crop').classList.toggle('absent', !s);
    setText('velocity', numeric(s?.speedKmh, 2));
    setText('accel', s ? (s.acceleration > 0 ? '+' : '') + numeric(s.acceleration, 2) : dash);
    setText('bearing', s?.heading == null ? dash : s.heading + degree);
    el('needle').hidden = s?.heading == null;
    el('needle').style.transform = 'rotate(' + ((s?.heading ?? 0) - 45) + 'deg)';
    setText('trip-median', 'Median ' + numeric(trip.medianSpeedKmh, 2) + ' km/h');
    setText('start', atTime(firstOf(trip)));
    setText('end', atTime(lastOf(trip)));
    const cursor = hit?.offset ?? (state.index < firstOf(trip) ? -1 : trip.samples.length);
    range('sample', trip.samples.length - 1, cursor, s ? atTime(s.index) : 'Outside selected movement');
    plotChart('profile', [[trip.samples.map(o => o.speedKmh), palette.mint]], cursor, trip);
    setText('completion', atTime(trip.completion));
    setText('sector', sectorRoute(trip));
    setText('route', mapRoute(trip) || 'Not established');
    el('route').classList.toggle('unresolved', !trip.journey);
    const band = road.bands.find(b => b.name === s?.band);
    setText('section', !s ? dash : band ? bandName(band) :
        s.arm === 'junction' ? 'Junction' : s.arm === 'outside' ? 'Outside network' : 'Unresolved');
    el('section').title = band?.name || '';
    setText('span', span ? numeric(span.length) + ' m' + dot + span.members.length + ' vehicles'
        : queued ? 'No measured span' : s ? 'Not flagged' : dash);
    setText('detector', s ? titleCase(s.detector) + dot + numeric(100 * s.confidence, 1) + '%' : dash);
    setText('tracker', s ? titleCase(s.tracker) : dash);
    setText('display', s ? titleCase(s.display) + dot + s.basis : dash);
    setText('proxy', s?.sizeProxy == null ? dash : numeric(s.sizeProxy, 2) + ' m');
    setText('link', s ? armName(s.arm) : dash);
    showColours(trip);
    setText('approach', s?.approach ? armName(s.approach) : dash);
    setText('direction', !s ? dash : s.direction === 'in' ? 'Inbound' :
        s.direction === 'out' ? 'Outbound' : 'Unresolved');
    setText('position', s ? s.lat.toFixed(6) + ', ' + s.lon.toFixed(6) : dash);
    setText('arrival', s ? explain(s.queue.arrival) : dash);
    setText('extension', s ? explain(s.queue.extension) : dash);
    setText('samples', trip.samples.length);
}
const scope = el('scope');
const kind = el('kind');
const query = el('query');
const geography = el('flow-scope');
const period = el('period');
let routeFilter = null;
const classifications = [...new Set(trips.map(t => t.className))].sort();
const withQueue = new Set(trips.filter(queuedIn));
const clean = (v) => v.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
const matchText = new Map(trips.map(t => [t,
    clean([t.className, userClass(t.className), sectorRoute(t), mapRoute(t)].join(' '))]));
let results = [];
function updateList() {
    const search = clean(query.value);
    results = trips.filter(t => {
        if (kind.value && t.className !== kind.value)
            return false;
        if (scope.value === 'journey' && !t.journey)
            return false;
        if (scope.value === 'sector' && t.journey)
            return false;
        if (scope.value === 'queue' && !withQueue.has(t))
            return false;
        if (routeFilter && (routeFilter.byMap ? mapRoute(t) : sectorRoute(t)) !== routeFilter.label)
            return false;
        if (/^\d+$/.test(search))
            return String(t.trackId) === search;
        return !search || matchText.get(t).includes(search);
    });
    const rows = document.createDocumentFragment();
    for (const trip of results) {
        const row = action(() => selectTrip(trip, trip.completion), '', 'columns record');
        row.dataset.track = String(trip.trackId);
        row.classList.add(trip.journey ? 'mapped' : 'unmapped');
        if (trip === state.trip)
            row.setAttribute('aria-current', 'true');
        const id = element('span', '#' + trip.trackId);
        id.append(element('small', userClass(trip.className)));
        const route = element('span', sectorRoute(trip));
        route.append(element('small', (mapRoute(trip) || 'Sector only') + (withQueue.has(trip) ? dot + 'Queue' : '')));
        row.append(id, route, element('span', atTime(trip.completion)));
        rows.append(row);
    }
    if (!results.length)
        rows.append(element('p', 'No matching movements.', 'empty'));
    el('results').replaceChildren(rows);
    el('route-filter').hidden = !routeFilter;
    if (routeFilter)
        setText('route-filter', (routeFilter.byMap ? 'Map: ' : 'Camera: ') + routeFilter.label + '  \u00d7');
    setText('matches', results.length + ' of ' + trips.length + ' movements');
    setText('matches-summary', results.filter(t => t.journey).length + ' mapped');
    el('movements').scrollTop = 0;
    state.preview = routeFilter && results.length ? { trips: results, byMap: routeFilter.byMap } : null;
    renderScene();
}
function resetFilters() {
    query.value = '';
    kind.value = '';
    scope.value = '';
    routeFilter = null;
}
function stepTrip(step) {
    const choices = state.trip && results.includes(state.trip) ? results : trips;
    if (!choices.length)
        return;
    const i = state.trip ? choices.indexOf(state.trip) : 0;
    const trip = choices[(i + step + choices.length) % choices.length];
    selectTrip(trip, trip.completion);
}
function barList(id, key, choose) {
    const counts = new Map();
    for (const trip of trips) {
        const value = key(trip);
        if (value)
            counts.set(value, (counts.get(value) ?? 0) + 1);
    }
    const rows = [...counts].sort((a, b) => b[1] - a[1]);
    const bars = rows.map(([label, n]) => {
        const button = action(() => choose(label), '', 'bar-row');
        const meter = element('span', '', 'bar');
        meter.style.setProperty('--portion', 100 * n / rows[0][1] + '%');
        button.append(element('span', id === 'classes' ? userClass(label) : label), meter, element('strong', String(n)));
        if (id === 'routes') {
            const group = { trips: trips.filter(t => key(t) === label), byMap: geography.value === 'map' };
            button.onmouseenter = button.onfocus = () => {
                state.preview = group;
                renderScene();
            };
            button.onmouseleave = button.onblur = () => {
                if (state.preview === group) {
                    state.preview = null;
                    renderScene();
                }
            };
        }
        return button;
    });
    el(id).replaceChildren(...(bars.length ? bars : [element('p', 'No qualifying routes.', 'empty')]));
}
function buildFlow() {
    state.preview = null;
    const byMap = geography.value === 'map';
    barList('routes', byMap ? mapRoute : sectorRoute, label => {
        resetFilters();
        routeFilter = { label, byMap };
        openTab('movements');
    });
    barList('classes', t => t.className, label => {
        resetFilters();
        kind.value = label;
        openTab('movements');
    });
    renderScene();
}
function reading(label, value) {
    const item = element('div');
    item.append(element('span', label), element('strong', String(value)));
    return item;
}
function selectBand(index) {
    state.band = index;
    if (index !== -1) {
        layers.bands = true;
        document.querySelector('[data-layer="bands"]').checked = true;
    }
    showBands();
    renderScene();
}
function buildBands() {
    const rows = road.bands.map((b, i) => {
        const button = action(() => selectBand(state.band === i ? -1 : i), '', 'columns road-row');
        button.title = b.name;
        const name = element('span', regionName(b.region));
        name.append(element('small', bandName(b)));
        button.append(name, element('span'), element('span'));
        return button;
    });
    el('bands').replaceChildren(...rows);
}
function sectionValues(i) {
    const b = road.bands[i];
    return period.value === 'all' ? [b.observed, b.median] : ticks[state.index].bands[i] ?? [0, null];
}
function showBands() {
    const whole = period.value === 'all';
    setText('band-count', whole ? 'IDs seen' : 'Now');
    el('clear-band').hidden = state.band < 0;
    road.bands.forEach((_, i) => {
        const row = el('bands').children[i];
        const [n, speed] = sectionValues(i);
        press(row, state.band === i);
        row.children[1].textContent = String(n);
        row.children[2].textContent = numeric(speed);
    });
}
function buildJumps() {
    const jumps = [
        { label: 'First queue', index: timeline.counts.findIndex(n => n > 0), value: '' },
        { label: 'Most queued', index: peakCount, value: String(timeline.counts[peakCount]) },
        { label: 'Longest span', index: peakSpan, value: numeric(timeline.lengths[peakSpan]) + ' m' },
    ];
    el('queue-jumps').replaceChildren(...jumps.filter((j, i) => j.index >= 0 &&
        (i === 0 || (i === 1 ? timeline.counts : timeline.lengths)[j.index] > 0)).map(j => {
        const button = action(() => seek(j.index), '', 'jump');
        button.append(element('span', j.label), element('strong', j.value), element('span', atTime(j.index)));
        return button;
    }));
    setText('queue-start', atTime(0));
    setText('queue-end', atTime(ticks.length - 1));
}
const queueMeasure = el('queue-measure');
function showQueues() {
    const tick = ticks[state.index];
    const slow = reading('Slow / stopped', tick.slow);
    slow.title = 'L3 threshold: ' + meta.slowKmh + ' km/h';
    el('queue-stats').replaceChildren(slow, reading('In queue', tick.queued.length), reading('Spans', tick.spans.length));
    const length = queueMeasure.value === 'length';
    setText('queue-legend', length ? 'Centre to centre, m' : 'Slow / stopped');
    el('queue-legend').classList.toggle('counts', !length);
    plotChart('queue-chart', length ? [[timeline.lengths, palette.amber]]
        : [[timeline.slow, palette.sky], [timeline.counts, palette.amber]], state.index);
    range('queue-time', ticks.length - 1, state.index, atTime(state.index) + dot +
        (length ? numeric(timeline.lengths[state.index]) + ' m' : tick.slow + ' slow, ' + tick.queued.length + ' queued'));
    const groups = document.createDocumentFragment();
    const addGroup = (region, members, length) => {
        const row = element('div', '', 'group');
        const head = element('div', '', 'split');
        head.append(element('strong', regionName(region)), element('span', members.length + ' in queue' +
            (length == null ? '' : dot + numeric(length) + ' m')));
        row.append(head);
        for (const h of hits[state.index]) {
            if (members.includes(h.trip.trackId) && h.sample.queue.region === region) {
                row.append(action(() => selectTrip(h.trip, state.index), '#' + h.trip.trackId));
            }
        }
        groups.append(row);
    };
    for (const span of tick.spans)
        addGroup(span.region, span.members, span.length);
    const loose = tick.queued.filter(q => !tick.spans.some(g => g.region === q.region && g.members.includes(q.id)));
    for (const region of new Set(loose.map(q => q.region))) {
        addGroup(region, loose.filter(q => q.region === region).map(q => q.id));
    }
    if (!tick.queued.length)
        groups.append(element('p', 'No queue flagged at this sample.', 'empty'));
    el('groups').replaceChildren(groups);
}
function renderPanel() {
    if (state.tab === 'inspect')
        showDetails();
    if (state.tab !== 'traffic')
        return;
    if (state.mode === 'queues')
        showQueues();
    else if (state.mode === 'roads')
        showBands();
    else {
        setText('flow-so-far', ticks[state.index].completed);
    }
}
function openMode(mode) {
    state.preview = null;
    state.mode = mode;
    if (mode !== 'roads')
        state.band = -1;
    for (const button of document.querySelectorAll('[data-mode]')) {
        press(button, button.dataset.mode === mode);
        el(button.dataset.mode).hidden = button.dataset.mode !== mode;
    }
    el('traffic').scrollTop = 0;
    renderPanel();
    renderScene();
}
function openTab(tab) {
    state.preview = null;
    state.tab = tab;
    if (tab !== 'traffic')
        state.band = -1;
    for (const button of document.querySelectorAll('[data-tab]')) {
        press(button, button.dataset.tab === tab);
        el(button.dataset.tab).hidden = button.dataset.tab !== tab || (tab === 'inspect' && !state.trip);
    }
    el('no-selection').hidden = tab !== 'inspect' || !!state.trip;
    if (tab === 'movements')
        updateList();
    renderPanel();
    renderScene();
}
function bindPanels() {
    for (const button of document.querySelectorAll('[data-tab]')) {
        button.onclick = () => openTab(button.dataset.tab);
    }
    for (const button of document.querySelectorAll('[data-mode]')) {
        button.onclick = () => openMode(button.dataset.mode);
    }
    const completed = reading('Completed', 0);
    completed.lastElementChild.id = 'flow-so-far';
    completed.title = 'Qualifying movements completed up to the playhead';
    el('flow-counts').replaceChildren(completed, reading('Total movements', trips.length), reading('Mapped', meta.mappedCount));
    const mix = element('div', '', 'split mix');
    mix.append(element('span', kpis.vehicleMovements + ' vehicle movements'), element('span', kpis.pedestrianCrossings + ' pedestrian crossings'));
    el('classes').before(mix);
    buildFlow();
    buildBands();
    buildJumps();
    period.onchange = () => { showBands(); renderScene(); };
    queueMeasure.onchange = showQueues;
    geography.onchange = buildFlow;
    el('clear-band').onclick = () => selectBand(-1);
    for (const [value, label] of [['', 'All movements'], ['journey', 'Mapped'], ['sector', 'Sector only'], ['queue', 'Queued at least once']]) {
        scope.add(new Option(label, value));
    }
    for (const name of classifications)
        kind.add(new Option(userClass(name), name));
    query.oninput = kind.onchange = scope.onchange = updateList;
    query.onkeydown = e => {
        if (e.key === 'Enter' && results.length === 1)
            selectTrip(results[0], results[0].completion);
    };
    el('clear-filter').onclick = () => { resetFilters(); updateList(); query.focus(); };
    el('route-filter').onclick = () => { routeFilter = null; updateList(); };
    el('find').onclick = () => {
        resetFilters();
        openTab('movements');
        query.focus();
    };
    el('prev-id').onclick = () => stepTrip(-1);
    el('next-id').onclick = () => stepTrip(1);
    el('complete').onclick = () => { if (state.trip)
        seek(state.trip.completion); };
    const evidence = el('evidence');
    evidence.ontoggle = () => {
        if (evidence.open)
            evidence.scrollIntoView({ block: 'nearest' });
    };
    el('return').onclick = () => { if (state.trip)
        seek(firstOf(state.trip)); };
    el('play-trip').onclick = () => {
        if (state.trip)
            playMovement(state.trip);
    };
    el('sample').oninput = e => {
        if (state.trip)
            seek(state.trip.samples[e.target.valueAsNumber].index);
    };
    el('queue-time').oninput = e => seek(e.target.valueAsNumber);
    openTab('inspect');
}
