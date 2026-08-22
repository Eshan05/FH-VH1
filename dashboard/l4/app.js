"use strict";
const lastTick = ticks.length - 1;
const seekBar = el('seek');
let pending = null;
let playAfterSeek = false;
let stopAt = null;
let callback = null;
const hasVideoClock = typeof film.requestVideoFrameCallback === 'function';
function iconButton(id, symbol, caption) {
    const b = el(id);
    b.title = caption;
    b.setAttribute('aria-label', caption);
    b.querySelector('use').setAttribute('href', '#i-' + symbol);
}
function playing(value) {
    iconButton('play', value ? 'pause' : 'play', value ? 'Pause' : 'Play');
}
function paint() {
    limitView();
    renderScene();
    renderTimeline();
    renderPanel();
}
// Commit one presentation time and its two camera views together. All evidence
// uses this sample index, never an independent wall-clock timer.
function present(i) {
    if (film.seeking || film.readyState < 2)
        return;
    paired.drawImage(film, 0, 0);
    state.index = clamp(i, 0, lastTick);
    ready = true;
    el('loading').hidden = true;
    paint();
    el('app').dataset.index = String(state.index);
}
function pause() {
    playAfterSeek = false;
    stopAt = null;
    if (callback !== null)
        film.cancelVideoFrameCallback(callback);
    callback = null;
    film.pause();
    playing(false);
}
function delivery(index) {
    if (pending !== null || film.seeking || film.paused)
        return;
    if (stopAt !== null && index >= stopAt) {
        const last = stopAt;
        pause();
        if (index === last)
            present(last);
        else
            seek(last);
        return;
    }
    if (index !== state.index)
        present(index);
}
function nextFrame() {
    callback = film.requestVideoFrameCallback((_, info) => {
        callback = null;
        delivery(Math.round(info.mediaTime * road.fps));
        if (!film.paused && pending === null)
            nextFrame();
    });
}
function resume() {
    playing(true);
    const promise = film.play();
    if (hasVideoClock && callback === null)
        nextFrame();
    promise.catch(error => {
        if (error.name !== 'AbortError') {
            pause();
            fail('Playback unavailable. Open this folder in an H.264-capable browser.');
        }
    });
}
function finishSeek() {
    if (pending === null || film.seeking || film.readyState < 2)
        return;
    // The requested time is inside the frame, not exactly on a codec boundary.
    if (Math.floor(film.currentTime * road.fps) !== pending)
        return;
    const i = pending;
    pending = null;
    present(i);
    if (playAfterSeek) {
        playAfterSeek = false;
        resume();
    }
}
function seek(index, playTo) {
    pause();
    pending = clamp(Math.round(index), 0, lastTick);
    stopAt = playTo ?? null;
    playAfterSeek = playTo !== undefined;
    playing(playAfterSeek);
    state.hovered = null;
    if (film.readyState >= 1)
        film.currentTime = (pending + 0.2) / road.fps;
}
function togglePlayback() {
    if (!film.paused || playAfterSeek)
        pause();
    else if (pending !== null) {
        playAfterSeek = true;
        playing(true);
    }
    else if (state.index >= lastTick)
        seek(0, lastTick);
    else
        resume();
}
function playMovement(trip) {
    seek(firstOf(trip), lastOf(trip));
}
function selectTrip(trip, index) {
    pause();
    state.trip = trip;
    state.hovered = null;
    if (index !== state.index)
        zoomAt(1);
    if (index !== state.index || pending !== null)
        seek(index);
    openTab('inspect');
    el('inspect').scrollTop = 0;
    if (matchMedia('(max-width: 860px)').matches)
        document.querySelector('.primary').scrollIntoView();
}
function bindClock() {
    const setup = () => {
        if (film.videoWidth !== road.width || film.videoHeight !== road.height + road.cameraHeight ||
            Math.abs(film.duration * road.fps - ticks.length) > 0.1) {
            fail('The video and the analysis clock do not match.');
            return;
        }
        seek(state.index);
    };
    film.onseeked = finishSeek;
    film.onloadeddata = finishSeek;
    film.oncanplay = finishSeek;
    film.onended = () => {
        const end = stopAt ?? lastTick;
        pause();
        if (state.index !== end)
            seek(end);
    };
    film.ontimeupdate = () => {
        if (!hasVideoClock)
            delivery(Math.floor(film.currentTime * road.fps));
    };
    const videoError = () => fail('Cannot decode replay.mp4. Check the recording folder and H.264 support.');
    film.onerror = videoError;
    if (film.error)
        videoError();
    else if (film.readyState >= 1)
        setup();
    else
        film.onloadedmetadata = setup;
}
function updateTicks() {
    const amount = Math.min(lastTick, Math.max(2, Math.floor(el('timeline').clientWidth / 102)));
    const labels = Array.from({ length: amount + 1 }, (_, j) => {
        const index = Math.round(lastTick * j / Math.max(1, amount));
        const item = element('span', stamp(ticks[index].sourceTime, false));
        item.style.left = (index / Math.max(1, lastTick) * 100) + '%';
        return item;
    });
    el('ticks').replaceChildren(...labels);
}
function bindPlots() {
    const tooltip = el('tooltip');
    for (const id of ['seek', 'sample', 'queue-time']) {
        const slider = el(id);
        slider.onpointermove = e => {
            const box = slider.getBoundingClientRect();
            const index = Math.round(clamp((e.clientX - box.left) / box.width, 0, 1) * Number(slider.max));
            const s = id === 'sample' ? state.trip?.samples[index] : null;
            const time = s?.index ?? index;
            const f = ticks[time];
            const value = s ? numeric(s.speedKmh, 2) + ' km/h' :
                id === 'seek' ? f.active + ' users' + dot + f.queued.length + ' queued' :
                    queueMeasure.value === 'count' ? f.slow + ' slow' + dot + f.queued.length + ' queued' :
                        f.spans.length ? numeric(timeline.lengths[time]) + ' m' : 'No span';
            tooltip.textContent = atTime(time) + dot + value;
            tooltip.hidden = false;
            tooltip.style.left = clamp(e.clientX - tooltip.offsetWidth / 2, 5, innerWidth - tooltip.offsetWidth - 5) + 'px';
            tooltip.style.top = Math.max(4, box.top - 33) + 'px';
        };
        slider.onpointerleave = slider.onpointercancel = () => { tooltip.hidden = true; };
    }
    window.addEventListener('scroll', () => { tooltip.hidden = true; }, true);
    setText('duration', '/ ' + atTime(lastTick));
    seekBar.oninput = () => seek(seekBar.valueAsNumber);
    el('play').onclick = togglePlayback;
    el('restart').onclick = () => seek(0);
    el('back').onclick = () => seek((pending ?? state.index) - 1);
    el('forward').onclick = () => seek((pending ?? state.index) + 1);
    el('peak').onclick = () => seek(peakSpan);
    el('peak').disabled = !timeline.lengths[peakSpan];
    const rate = el('rate');
    rate.onchange = () => { film.playbackRate = Number(rate.value); };
}
function updateKey() {
    const items = [['Mapped', palette.mint]];
    if (layers.other)
        items.push(['Sector only', palette.sky]);
    if (layers.queues)
        items.push(['Queued', palette.amber]);
    if (layers.context)
        items.push(['Other', palette.dim]);
    el('key').replaceChildren(...items.map(([label, color]) => {
        const entry = element('span', label);
        entry.style.setProperty('--color', color);
        return entry;
    }));
}
function swapPanes() {
    state.swapped = !state.swapped;
    const map = el('map-pane'), camera = el('camera-pane');
    const [primary, inset] = state.swapped ? [camera, map] : [map, camera];
    primary.className = 'pane primary';
    inset.className = 'pane inset';
    primary.append(el('layer-tool'));
    inset.append(el('swap'));
    paint();
}
function closeMenus(focus = false) {
    for (const btn of document.querySelectorAll('[aria-expanded="true"]')) {
        el(btn.getAttribute('aria-controls')).hidden = true;
        btn.setAttribute('aria-expanded', 'false');
        if (focus)
            btn.focus();
    }
}
function bindControls() {
    for (const btn of document.querySelectorAll('[aria-expanded]')) {
        const menu = el(btn.getAttribute('aria-controls'));
        btn.onclick = () => {
            const show = menu.hidden;
            closeMenus();
            menu.hidden = !show;
            btn.setAttribute('aria-expanded', String(show));
        };
        menu.addEventListener('click', e => {
            if (e.target.closest('a'))
                closeMenus();
        });
    }
    for (const checkbox of document.querySelectorAll('[data-layer]')) {
        checkbox.onchange = () => {
            layers[checkbox.dataset.layer] = checkbox.checked;
            if (!layers.bands && state.band !== -1)
                selectBand(-1);
            updateKey();
            renderScene();
        };
    }
    document.addEventListener('pointerdown', e => {
        if (!e.target.closest('.popup'))
            closeMenus();
    });
    document.addEventListener('keydown', e => {
        if (e.key === 'Escape')
            closeMenus(true);
        if (e.altKey || e.ctrlKey || e.metaKey || e.target.closest('input, select, textarea, summary, a'))
            return;
        if (e.key === ' ' && !e.target.closest('button')) {
            e.preventDefault();
            togglePlayback();
        }
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
            e.preventDefault();
            seek((pending ?? state.index) + (e.key === 'ArrowRight' ? 1 : -1));
        }
    });
    el('swap').onclick = swapPanes;
    el('expand').hidden = !document.fullscreenEnabled;
    el('expand').onclick = () => {
        if (document.fullscreenElement)
            void document.exitFullscreen();
        else
            void document.documentElement.requestFullscreen();
    };
    document.onfullscreenchange = () => {
        if (document.fullscreenElement)
            iconButton('expand', 'minimize', 'Exit full screen');
        else
            iconButton('expand', 'maximize', 'Full screen');
    };
    const resize = new ResizeObserver(() => { updateTicks(); paint(); });
    for (const canvas of document.querySelectorAll('canvas:not(#crop)'))
        resize.observe(canvas);
}
document.title = meta.title + ' | ' + meta.location;
setText('location', meta.location);
bindScene();
bindPanels();
bindPlots();
bindControls();
updateKey();
bindClock();
