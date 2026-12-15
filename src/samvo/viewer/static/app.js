import { createScene } from './scene.js';

const $ = id => document.getElementById(id);
const layers = { sensors: false, colliders: false, vectors: false, trails: false };
const warnings = new Set();
function warn(message) {
    warnings.add(message);
    $('errors').hidden = false;
    $('errors').textContent = [...warnings].join('\n');
}

async function request(path, post = false) {
    const response = await fetch(path, post ? { method: 'POST', headers: { 'X-Samvo': '1' } } : {});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    return data;
}

function table(id, pairs) {
    const nodes = [];
    for (const [label, value] of pairs) {
        const dt = document.createElement('dt'), dd = document.createElement('dd');
        dt.textContent = label;
        dd.textContent = value;
        nodes.push(dt, dd);
    }
    $(id).replaceChildren(...nodes);
}

function profile({ profile: p, metrics }) {
    if (!p) {
        table('profile', [['Сущности', metrics.entities], ['События', metrics.events], ['Цели', metrics.active_actions]]);
        $('window').textContent = 'В записи нет замеров процесса.';
        return;
    }
    const number = (v, unit = '', scale = 1) => v == null ? '—' : `${(v * scale).toFixed(2)}${unit}`;
    table('profile', [
        ['RTF', number(p.rtf, '×')], ['Средний шаг', number(p.mean_step_s, ' мс', 1000)],
        ['CPU', number(p.cpu_percent, ' %')], ['Пик памяти', number(p.peak_memory_bytes, ' МиБ', 1 / 2**20)],
        ['Активации/с', number(p.activations_per_s)], ['Агенты', p.agents],
    ]);
    $('window').textContent = `Процесс сессии · ${p.steps} шаг. · ${number(p.wall_s, ' мс', 1000)} без пауз`;
}

function actionText(action) {
    return `${action.action_id}(${action.args.map(x => JSON.stringify(x)).join(', ')}) · шаг ${action.issued}`;
}

function inspect(scene, { frame, results }, uid) {
    const item = frame.entities.find(e => e.uid === uid);
    $('focus').disabled = !item || !scene.types[item.type].visual;
    const pairs = [];
    if (item) {
        for (const [name, value] of Object.entries(item.fields)) {
            const unit = scene.types[item.type].fields[name].unit;
            pairs.push([name, JSON.stringify(value) + (unit ? ` ${unit}` : '')]);
        }
        const groups = Object.keys(frame.groups).filter(key => frame.groups[key].includes(uid));
        pairs.push(['Группы', groups.join(', ') || '—']);
    }
    table('fields', pairs);
    $('actions').textContent = frame.actions.filter(a => a.target_uid === uid).map(actionText).join('\n') || '—';
    const result = results[uid];
    $('result').textContent = result ? `${actionText(result.action)} → ${result.reason} · шаг ${result.step}` : '—';
    const sensors = (frame.sensors ?? []).filter(s => s.uid === uid);
    $('sensorInfo').textContent = sensors.length ? '\n' + sensors.map(({ name, kind, uid, ...params }) =>
        `${name}: ${kind} ${Object.entries(params).map(([k, v]) => `${k}=${v}`).join(', ')}`).join('\n') : '';
}

function journal({ frame, logs }) {
    const { logs_dropped, logs_truncated } = frame.metrics;
    $('logInfo').textContent = `Публичные · показано ${logs.length} · пропущено ${logs_dropped} · усечено ${logs_truncated}`;
    const text = logs.map(r => `${r.step}  ${r.level}  ${r.source}${r.uid == null ? '' : ` · UID ${r.uid}`}  ${r.text}`).join('\n');
    if ($('logs').textContent !== text) {
        $('logs').textContent = text;
        $('logs').scrollTop = $('logs').scrollHeight;
    }
}

async function series(start = false) {
    $('series').hidden = false;
    $('start').disabled = true;
    try {
        const data = await request('series', start);
        $('exports').replaceChildren();
        $('start').disabled = data.state === 'running';
        if (data.state === 'running') {
            $('status').textContent = 'Выполняется…';
            setTimeout(series, 500);
        } else if (data.state === 'complete') {
            const { ok, error, timeout } = data.counts;
            $('status').textContent = `Успешно: ${ok} · ошибки: ${error} · тайм-ауты: ${timeout}`;
            for (const file of data.exports) {
                const link = document.createElement('a');
                link.href = link.download = link.textContent = file;
                $('exports').append(link);
            }
        } else $('status').textContent = data.error ?? data.name;
    } catch (error) {
        $('status').textContent = error.message;
        $('start').disabled = false;
    }
}

async function main() {
    const { scene, steps, limit, name, series: available } = await request('session');
    const hz = scene.physics_hz;
    $('name').textContent = name;
    $('mode').textContent = steps ? 'Запись' : 'Сессия';
    $('seek').max = steps ? steps.length - 1 : limit;
    $('seek').disabled = !steps;
    if (available) {
        $('start').onclick = () => series(true);
        series();
    }
    let renderer, current, selected, index = 0, busy = false, playing = false;
    let pendingSeek, previousTime, target, animation;
    function draw() {
        if (!current) return;
        renderer?.update(scene, current.frame, selected, layers, current.trails, $('quality').value);
    }
    function choose(uid) {
        selected = uid;
        $('uid').value = String(uid);
        inspect(scene, current, uid);
        draw();
    }
    try {
        renderer = createScene(document.querySelector('canvas'), choose, warn);
    } catch (error) {
        warn(error.message);
    }
    $('reset').onclick = () => renderer?.reset();
    $('focus').onclick = () => renderer?.focus(selected);
    $('quality').onchange = draw;
    $('uid').onchange = () => choose(Number($('uid').value));
    function controls() {
        $('play').disabled = !current || current.done || (busy && !playing);
        $('play').textContent = playing ? 'Пауза' : 'Пуск';
        $('step').disabled = playing || busy || !current || current.done;
    }
    function render() {
        const { frame, done } = current;
        if (done) playing = false;
        $('clock').textContent = `${frame.step} / ${limit} · ${frame.time_s.toFixed(3)} с`;
        $('seek').value = steps ? index : frame.step;
        $('total').textContent = `UID: ${frame.entities.length}`;
        $('empty').hidden = frame.entities.some(e => scene.types[e.type].visual);
        const options = $('uid').options;
        if (options.length !== frame.entities.length || frame.entities.some((e, i) => Number(options[i].value) !== e.uid)) {
            $('uid').replaceChildren(...frame.entities.map(e => new Option(`${e.uid} · ${e.type}`, e.uid)));
        }
        choose(frame.entities.some(e => e.uid === selected) ? selected : frame.entities[0]?.uid);
        profile(frame);
        journal(current);
    }
    async function read(value) {
        if (busy) {
            pendingSeek = value;
            return;
        }
        busy = true;
        controls();
        try {
            current = await request(`frame/${value}/${Number(layers.trails)}`, true);
            if (steps) index = value;
            render();
        } catch (error) {
            playing = false;
            warn(error.message);
        } finally {
            busy = false;
            controls();
            if (pendingSeek !== undefined) {
                const next = pendingSeek;
                pendingSeek = undefined;
                read(next);
            }
        }
    }
    for (const key of Object.keys(layers)) {
        $(key).onchange = () => {
            layers[key] = $(key).checked;
            if (key === 'trails' && layers.trails && current) read(steps ? index : 0);
            else draw();
        };
    }
    // Учитываем интервалы именно между базовыми шагами, в том числе в редкой записи.
    function tick(now) {
        if (!playing) return;
        target += Math.min(250, now - previousTime) * hz * Number($('speed').value) / 1000;
        previousTime = now;
        if (!busy) {
            if (steps) {
                let next = index;
                while (next + 1 < steps.length && steps[next + 1] <= target) next++;
                if (next !== index) read(next);
            } else {
                const count = Math.min(256, Math.floor(target) - current.frame.step);
                if (count > 0) read(count);
            }
        }
        animation = requestAnimationFrame(tick);
    }
    $('play').onclick = () => {
        cancelAnimationFrame(animation);
        playing = !playing;
        if (playing) {
            target = current.frame.step;
            previousTime = performance.now();
            animation = requestAnimationFrame(tick);
        }
        controls();
    };
    $('step').onclick = () => read(steps ? index + 1 : 1);
    $('seek').oninput = () => {
        playing = false;
        controls();
        read(Number($('seek').value));
    };
    await read(0);
}

main().catch(error => warn(error.message));
