import * as THREE from './engine.js';
import { OrbitControls, GLTFLoader } from './engine.js';

const TAU = 2 * Math.PI;
const SIZE = [0.4, 0.4, 0.4];
const X = new THREE.Vector3(1, 0, 0);
const Y = new THREE.Vector3(0, 1, 0);
const Z = new THREE.Vector3(0, 0, 1);
const sensorColor = new THREE.Color(0x71bcff);
const colliderColor = new THREE.Color(0xff8a82);
const velocityColor = new THREE.Color(0x91f5a3);
const accelerationColor = new THREE.Color(0xffab5e);
const trailColor = new THREE.Color(0x4bcabf);

function vector(out, [x, y, z = 0]) {
    return out.set(x, y, z);
}

// Unit models: the base of a line or an arrow is the local origin.
function primitive(kind, color) {
    if (kind === 'line') {
        return new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), X]),
            new THREE.LineBasicMaterial({ color }),
        );
    }
    const material = new THREE.MeshStandardMaterial({ color, roughness: 0.65 });
    let geometry;
    switch (kind) {
        case 'box': geometry = new THREE.BoxGeometry(); break;
        case 'cylinder': geometry = new THREE.CylinderGeometry(0.5, 0.5, 1, 32).rotateX(TAU / 4); break;
        case 'capsule': geometry = new THREE.CapsuleGeometry(0.25, 0.5, 8, 24).rotateX(TAU / 4).scale(2, 2, 1); break;
        case 'cone': geometry = new THREE.ConeGeometry(0.5, 1, 32).rotateX(TAU / 4); break;
        case 'plane':
            geometry = new THREE.PlaneGeometry();
            material.side = THREE.DoubleSide;
            break;
        case 'ring': geometry = new THREE.TorusGeometry(0.46, 0.04, 12, 48); break;
        case 'arrow': {
            const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.7, 12), material);
            const tip = new THREE.Mesh(new THREE.ConeGeometry(0.15, 0.3, 20), material);
            shaft.rotation.z = tip.rotation.z = -TAU / 4;
            shaft.position.x = 0.35;
            tip.position.x = 0.85;
            return new THREE.Group().add(shaft, tip);
        }
        default: geometry = new THREE.SphereGeometry(0.5, 32, 20);
    }
    return new THREE.Mesh(geometry, material);
}

function fallback({ visual, agent }) {
    const model = new THREE.Group();
    for (const part of visual.parts ?? [visual]) {
        const shape = primitive(part.primitive, part.color ?? visual.color ?? 0x2bd4c3);
        shape.scale.fromArray(part.size ?? visual.size ?? SIZE);
        if (part.offset) shape.position.fromArray(part.offset);
        if (part.rotation) shape.rotation.set(...part.rotation);
        model.add(shape);
    }
    if (agent && !visual.parts) {
        const [length, width, height] = visual.size ?? SIZE;
        const marker = primitive('cone', 0xd8fff8);
        marker.rotation.y = TAU / 4;
        marker.scale.set(0.32 * height, 0.32 * width, 0.42 * length);
        marker.position.x = 0.64 * length;
        model.add(marker);
    }
    return model;
}

async function loadModel(resource, signal) {
    const response = await fetch(`model/${encodeURIComponent(resource)}`, { signal, redirect: 'error' });
    if (!response.ok) throw new Error('Ресурс недоступен');
    const bytes = await response.arrayBuffer();
    if (new DataView(bytes).getUint32(0, true) !== 0x46546c67) throw new Error('Ожидался GLB');

    const manager = new THREE.LoadingManager();
    // GLTFLoader creates blob URLs for images in the binary chunk. A file
    // must not supply its own blob URLs, network paths or relative paths.
    manager.setURLModifier(url => {
        if (/^(blob|data):/i.test(url)) return url;
        throw new Error('Внешняя ссылка в GLB');
    });
    const loader = new GLTFLoader(manager);
    loader.register(parser => ({
        name: 'SamvoEmbeddedResources',
        beforeRoot() {
            for (const list of [parser.json.buffers, parser.json.images]) {
                for (const { uri } of list ?? []) {
                    if (uri !== undefined && !/^data:/i.test(uri)) throw new Error('Внешняя ссылка в GLB');
                }
            }
        },
    }));
    const { scene } = await loader.parseAsync(bytes, '');
    scene.traverse(node => { if (node.isLight) node.visible = false; });
    if (new THREE.Box3().setFromObject(scene).isEmpty()) {
        disposeModel(scene);
        throw new Error('Пустая сцена GLB');
    }
    // glTF is Y-up; preserve the authored origin and metre scale.
    const model = new THREE.Group().add(scene);
    model.rotation.x = TAU / 4;
    return model;
}

// Clones share their template's geometry, materials and textures. Release
// them only when replacing the whole replay, including late loads.
function disposeModel(model) {
    const resources = new Set();
    model.traverse(node => {
        if (node.geometry) resources.add(node.geometry);
        if (node.skeleton) resources.add(node.skeleton);
        if (node.isInstancedMesh) resources.add(node);
        if (!node.material) return;
        for (const material of Array.isArray(node.material) ? node.material : [node.material]) {
            resources.add(material);
            for (const value of Object.values(material)) {
                if (value?.isTexture) resources.add(value);
            }
        }
    });
    for (const resource of resources) {
        resource.dispose();
        if (resource.isTexture) resource.image?.close?.();
    }
}

// One dynamic draw call for every debug layer. Grow only at the high-water
// mark; changing a pose or seeking the replay never creates per-UID buffers.
class Outlines extends THREE.LineSegments {
    constructor() {
        super(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({
            vertexColors: true, transparent: true, opacity: 0.86, depthTest: false,
        }));
        this.frustumCulled = false;
        this.a = new THREE.Vector3();
        this.b = new THREE.Vector3();
        this.tip = new THREE.Vector3();
        this.side = new THREE.Vector3();
        this.count = 0;
        this.geometry.setDrawRange(0, 0);
    }

    segment(a, b, color) {
        const i = this.count;
        if (!this.positions || i === this.positions.count) {
            const geometry = new THREE.BufferGeometry();
            for (const name of ['position', 'color']) {
                const data = new Float32Array(3 * Math.max(256, i * 2));
                if (i) data.set(this.geometry.attributes[name].array);
                geometry.setAttribute(name, new THREE.BufferAttribute(data, 3).setUsage(THREE.DynamicDrawUsage));
            }
            this.geometry.dispose();
            this.geometry = geometry;
            this.positions = geometry.attributes.position;
            this.colors = geometry.attributes.color;
        }
        this.positions.setXYZ(i, a.x, a.y, a.z);
        this.positions.setXYZ(i + 1, b.x, b.y, b.z);
        this.colors.setXYZ(i, color.r, color.g, color.b);
        this.colors.setXYZ(i + 1, color.r, color.g, color.b);
        this.count += 2;
    }

    arc(pose, radius, u, v, color, half = Math.PI, offset = 0) {
        const steps = Math.max(1, Math.ceil(48 * half / Math.PI));
        for (let i = 0; i <= steps; i++) {
            const angle = half * (2 * i / steps - 1);
            this.b.copy(u).multiplyScalar(radius * Math.cos(angle))
                .addScaledVector(v, radius * Math.sin(angle)).addScaledVector(X, offset)
                .applyQuaternion(pose.quaternion).add(pose.position);
            if (i) this.segment(this.a, this.b, color);
            if (half < Math.PI && (i === 0 || i === steps)) this.segment(pose.position, this.b, color);
            this.a.copy(this.b);
        }
    }

    range(pose, radius, spatial, color, angle = TAU) {
        if (!(radius > 0)) return;
        const half = angle / 2;
        this.arc(pose, radius, X, Y, color, half);
        if (spatial) {
            this.arc(pose, radius, X, Z, color, half);
            if (angle === TAU) this.arc(pose, radius, Y, Z, color);
            else this.arc(pose, radius * Math.sin(half), Y, Z, color, Math.PI, radius * Math.cos(half));
        }
    }

    arrow(origin, direction, color) {
        const length = direction.length();
        if (!length) return;
        this.tip.copy(origin).add(direction);
        this.segment(origin, this.tip, color);
        this.side.crossVectors(direction, Math.abs(direction.z) > 0.9 * length ? Y : Z)
            .setLength(0.07 * length);
        this.b.copy(this.tip).addScaledVector(direction, -0.16).add(this.side);
        this.segment(this.tip, this.b, color);
        this.segment(this.tip, this.b.addScaledVector(this.side, -2), color);
    }

    update(frame, poses, types, layers, trails) {
        this.count = 0;
        if (layers.vectors || layers.colliders || layers.trails) {
            for (const pose of poses.values()) {
                const { uid, type, fields } = pose.entity;
                if (layers.colliders && types[type].collider) {
                    this.range(pose, fields.radius, types[type].collider === 'sphere', colliderColor);
                }
                if (layers.vectors) {
                    if (Array.isArray(fields.velocity)) this.arrow(pose.position, vector(this.a, fields.velocity), velocityColor);
                    if (Array.isArray(fields.acceleration)) this.arrow(pose.position, vector(this.a, fields.acceleration), accelerationColor);
                }
                const path = layers.trails && trails[uid];
                if (path) {
                    for (let i = 1; i < path.length; i++) {
                        this.segment(vector(this.a, path[i - 1]), vector(this.b, path[i]), trailColor);
                    }
                }
            }
        }
        if (layers.sensors) {
            for (const sensor of frame.sensors ?? []) {
                const pose = poses.get(sensor.uid);
                if (!pose) continue;
                const { fields } = pose.entity;
                const spatial = fields.position.length === 3;
                switch (sensor.kind) {
                    case 'Radius':
                    case 'FieldOfView':
                        this.range(pose, sensor.radius, spatial, sensorColor, sensor.angle);
                        break;
                    case 'Ray':
                        this.b.copy(X).applyQuaternion(pose.quaternion).multiplyScalar(sensor.length);
                        this.segment(pose.position, this.b.add(pose.position), sensorColor);
                        break;
                    case 'Distance': {
                        const target = poses.get(sensor.target_uid);
                        if (target) this.segment(pose.position, target.position, sensorColor);
                        break;
                    }
                    case 'Contact': this.range(pose, fields.radius, spatial, sensorColor); break;
                    case 'Orientation': this.arrow(pose.position, this.a.copy(X).applyQuaternion(pose.quaternion), sensorColor); break;
                    case 'Velocity':
                        if (fields.velocity) this.arrow(pose.position, vector(this.a, fields.velocity), sensorColor);
                        break;
                    case 'Position':
                        for (const axis of spatial ? [X, Y, Z] : [X, Y]) {
                            this.segment(this.a.copy(pose.position).addScaledVector(axis, -0.1),
                                this.b.copy(pose.position).addScaledVector(axis, 0.1), sensorColor);
                        }
                }
            }
        }
        this.visible = this.count > 0;
        this.geometry.setDrawRange(0, this.count);
        if (this.visible) this.positions.needsUpdate = this.colors.needsUpdate = true;
    }
}

export function createScene(canvas, onPick, warn) {
    const context = canvas.getContext('webgl2', { antialias: true });
    if (!context) throw new Error('Для 3D-сцены нужен WebGL 2. Проверьте аппаратное ускорение браузера.');
    const renderer = new THREE.WebGLRenderer({ canvas, context });
    const world = new THREE.Scene();
    world.background = new THREE.Color(0x101928);
    const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 1000);
    camera.up.copy(Z);
    camera.position.set(1, -2, 2);
    const controls = new OrbitControls(camera, canvas);
    controls.minDistance = 0.01;
    const sun = new THREE.DirectionalLight(0xfff7ee, 2.4);
    sun.position.set(-3, -4, 7);
    const sky = new THREE.HemisphereLight(0xe4f6ff, 0x8097b5, 1.8);
    sky.position.copy(Z);
    const grid = new THREE.GridHelper(80, 80, 0x40516a, 0x29394f);
    grid.rotation.x = TAU / 4;
    const objects = new THREE.Group();
    const outlines = new Outlines();
    const selection = new THREE.Mesh(new THREE.RingGeometry(0.92, 1, 64),
        new THREE.MeshBasicMaterial({ color: 0xffbe55, depthTest: false, transparent: true }));
    selection.renderOrder = 1;
    selection.visible = false;
    world.add(sun, sky, grid, objects, outlines, selection);

    const poses = new Map();
    const templates = new Map();
    const assets = new Map();
    const bounds = new THREE.Box3();
    const sphere = new THREE.Sphere();
    let scene, selected, quality, loading;
    let generation = 0;
    let autoFit = true;
    let pending = false;

    function draw() {
        if (pending) return;
        pending = true;
        requestAnimationFrame(() => {
            pending = false;
            const distance = controls.getDistance();
            camera.near = distance / 1000;
            camera.far = distance * 1000;
            camera.updateProjectionMatrix();
            const step = 2 ** Math.floor(Math.log2(distance / 6));
            grid.scale.setScalar(step);
            grid.position.set(Math.round(controls.target.x / step) * step,
                Math.round(controls.target.y / step) * step, -0.002 * step);
            const pose = poses.get(selected);
            selection.visible = !!pose;
            if (pose) {
                bounds.setFromObject(pose).getBoundingSphere(sphere);
                selection.position.copy(sphere.center);
                selection.quaternion.copy(camera.quaternion);
                selection.scale.setScalar(Math.max(sphere.radius * 1.08, distance * 0.018));
            }
            renderer.render(world, camera);
        });
    }

    function fit(group) {
        bounds.setFromObject(group).getBoundingSphere(sphere);
        const half = Math.atan(Math.tan(camera.fov * Math.PI / 360) * Math.min(camera.aspect, 1));
        const distance = (bounds.isEmpty() ? 3 : Math.max(0.7, sphere.radius * 1.15)) / Math.sin(half);
        controls.target.copy(sphere.center);
        camera.position.set(0.65, -1.6, 1.7).setLength(distance).add(controls.target);
        controls.update();
        draw();
    }

    function reset() {
        autoFit = true;
        fit(objects);
    }

    function focus(uid) {
        const pose = poses.get(uid);
        if (pose) {
            autoFit = false;
            fit(pose);
        }
    }

    function resize() {
        const width = canvas.clientWidth, height = canvas.clientHeight;
        if (!width || !height) return;
        const ratio = quality === 'low' ? 1 : Math.min(2, Math.max(1.5, window.devicePixelRatio));
        renderer.setDrawingBufferSize(width, height, ratio);
        camera.aspect = width / height;
        if (autoFit) reset();
        else draw();
    }
    new ResizeObserver(resize).observe(canvas);
    controls.addEventListener('change', draw);
    controls.addEventListener('start', () => { autoFit = false; });

    let press;
    canvas.addEventListener('pointerdown', event => {
        press = event.isPrimary && event.button === 0 ? event : null;
    });
    canvas.addEventListener('pointerup', event => {
        if (press?.pointerId !== event.pointerId || Math.hypot(event.clientX - press.clientX, event.clientY - press.clientY) > 4) return;
        const rect = canvas.getBoundingClientRect();
        const pointer = new THREE.Vector2(2 * (event.clientX - rect.left) / rect.width - 1,
            1 - 2 * (event.clientY - rect.top) / rect.height);
        const ray = new THREE.Raycaster();
        ray.params.Line.threshold = ray.params.Points.threshold = controls.getDistance() * 4 / rect.height;
        ray.setFromCamera(pointer, camera);
        const hit = ray.intersectObjects(objects.children, true)[0];
        if (!hit) return;
        let root = hit.object;
        while (root.parent !== objects) root = root.parent;
        onPick(root.entity.uid);
    });

    function releasePose(pose) {
        // Instanced GLBs also own per-clone matrix and colour buffers.
        pose.traverse(node => { if (node.isInstancedMesh) node.dispose(); });
        pose.clear();
    }

    function setScene(next) {
        loading?.abort();
        loading = new AbortController();
        for (const pose of poses.values()) releasePose(pose);
        objects.clear();
        poses.clear();
        for (const template of templates.values()) disposeModel(template);
        for (const asset of assets.values()) if (asset) disposeModel(asset);
        templates.clear();
        assets.clear();
        scene = next;
        autoFit = true;
    }

    async function fetchAsset(resource, signal) {
        let model;
        try {
            model = await loadModel(resource, signal);
        } catch {
            if (!signal.aborted) warn(`Не удалось открыть ${scene.resources[resource]?.uri ?? resource}. Показан примитив. Нужен GLB со встроенными ресурсами.`);
            return;
        }
        if (signal.aborted) {
            disposeModel(model);
            return;
        }
        assets.set(resource, model);
        for (const pose of poses.values()) {
            if (scene.types[pose.entity.type].visual.resource === resource) {
                releasePose(pose);
                pose.add(model.clone());
            }
        }
        if (autoFit) reset();
        else draw();
    }

    function modelFor(type) {
        const description = scene.types[type];
        const { resource } = description.visual;
        if (resource) {
            if (assets.get(resource)) return assets.get(resource);
            if (!assets.has(resource)) {
                assets.set(resource, null);
                fetchAsset(resource, loading.signal);
            }
        }
        if (!templates.has(type)) templates.set(type, fallback(description));
        return templates.get(type);
    }

    function update(next, frame, selectedUid, layers, trails, nextQuality) {
        const changed = next !== scene;
        if (changed) setScene(next);
        const wasEmpty = !poses.size;
        generation++;
        selected = selectedUid;
        for (const entity of frame.entities) {
            const { uid, type, fields } = entity;
            if (!scene.types[type].visual || !fields.position) continue;
            let pose = poses.get(uid);
            if (!pose) {
                pose = new THREE.Group();
                poses.set(uid, pose);
                objects.add(pose);
            }
            if (pose.entity?.type !== type) {
                if (pose.entity) releasePose(pose);
                pose.add(modelFor(type).clone());
            }
            pose.entity = entity;
            pose.generation = generation;
            vector(pose.position, fields.position);
            const q = fields.orientation;
            if (Array.isArray(q) && q.length === 4) pose.quaternion.set(q[1], q[2], q[3], q[0]).normalize();
            else pose.rotation.set(0, 0, typeof q === 'number' ? q : 0);
        }
        for (const [uid, pose] of poses) {
            if (pose.generation !== generation) {
                releasePose(pose);
                objects.remove(pose);
                poses.delete(uid);
            }
        }
        outlines.update(frame, poses, scene.types, layers, trails);
        if (quality !== nextQuality) {
            quality = nextQuality;
            resize();
        } else if (changed || (wasEmpty && poses.size && autoFit)) reset();
        draw();
    }

    return { update, reset, focus };
}
