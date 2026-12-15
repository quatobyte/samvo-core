import json
from math import inf, nan, pi

import pytest

from samvo import Agent, Entity, Field, Module
from samvo.backends import Body2D, Body3D, KinematicBackend
from samvo.commands import Assignment, Packet
from samvo.core import simulate
from samvo.records import Replay
from samvo.sensors import (
    Contact,
    Distance,
    FieldOfView,
    Orientation,
    Position,
    Radius,
    Ray,
    Velocity,
)


class Cart(Body2D, Agent):
    charge: int = 5


class Track(Module):
    def setup(self, world):
        world.spawn(Cart, velocity=(2, 0), radius=0.5)
        world.spawn(Body2D, position=(2, 0), radius=0.5)


def run_track(models, path=None):
    scene = Track()
    scene.models = models
    backend = KinematicBackend({"dimensions": 2})
    return simulate(scene, backend, physics_hz=4, steps=4, seed=42, replay=path)


def test_primitive_compound_and_glb_preserve_collision_and_trajectory(tmp_path):
    expected = run_track(None)
    assert expected["entities"][0]["position"] == [1, 0]
    box = {"primitive": "box", "size": [7, 2, 1], "color": "#17aA4b"}
    arrow = {"primitive": "arrow", "offset": [-1, 0, 0], "rotation": [0, 0, pi / 2]}
    compound = {"parts": [box, arrow]}
    uri = "models/машина.glb"
    frames = None
    for i, model in enumerate((None, box, compound, uri)):
        path = tmp_path / f"track-{i}.svr"
        assert run_track({} if model is None else {"Cart": model}, path) == expected
        with Replay(path) as replay:
            cart = replay.scene["types"]["Cart"]
            assert cart["agent"] and cart["collider"] == "disk"
            assert not replay.scene["types"]["Body2D"]["agent"]
            visual = {"primitive": "sphere", "resource": None}
            if model == uri:
                assert replay.scene["resources"]["Cart"] == {"uri": uri}
                visual["resource"] = "Cart"
            elif model is not None:
                visual.update(model)
            assert cart["visual"] == visual
            trajectory = [replay.frame(step) for step in replay.steps]
            if frames is None:
                frames = trajectory
            else:
                assert trajectory == frames


def test_disabled_contacts_have_no_collider_even_with_public_radius(tmp_path):
    path = tmp_path / "ignore.svr"
    backend = KinematicBackend({"dimensions": 2, "contacts": "ignore"})
    simulate(Track(), backend, physics_hz=4, steps=0, seed=42, replay=path)
    with Replay(path) as replay:
        assert replay.scene["types"]["Cart"]["collider"] is None
        assert replay.frame(0)["entities"][0]["fields"]["radius"] == 0.5


def test_only_standard_geometry_follows_live_uids_without_measurements(tmp_path):
    class Probe(Body3D):
        secret: int = Field(default=716341, visible=False)

    class Marker(Entity):
        position: tuple[float, float, float]
        radius: float = 1

    class PrivateRay(Ray):
        def measure(self, world, uid, rng):
            yield world.get(uid).secret, None

    class Scene(Module):
        def setup(self, world):
            world.spawn(Probe, radius=0.25)
            world.spawn(Marker, position=(1, 0, 0))
            world.add_sensor(1, "near", Radius(2), noise=0.1, limit=1)
            world.add_sensor(1, "cone", FieldOfView(3, pi / 2))
            world.add_sensor(1, "beam", Ray(4))
            world.add_sensor(1, "range", Distance(2))
            world.add_sensor(1, "touch", Contact())
            world.add_sensor(1, "speed", Velocity())
            world.add_sensor(1, "pose", Orientation())
            world.add_sensor(1, "private", PrivateRay(5))
            world.add_sensor(2, "pose", Position())
            world.schedule(0, lambda w: w.destroy(1))

            def source(observations):
                (obs,) = observations
                self.values = {m.name: m.readings[0].value for m in obs.measurements if m.readings}
                return [Packet(obs.header)]

            assignment = Assignment(0, {}, owner_uid=1)
            world.configure_commands(actions=[], assignments=[assignment], source=source)

    path = tmp_path / "sensors.svr"
    scene = Scene()
    simulate(scene, KinematicBackend(), physics_hz=4, steps=1, seed=42, replay=path)
    assert scene.values["private"] == 716341
    with Replay(path) as replay:
        types = replay.scene["types"]
        assert types["Probe"]["collider"] == "sphere"
        assert types["Marker"]["collider"] is None
        assert types["Agent"]["visual"] is None
        first, last = replay.frame(0), replay.frame(1)
        pose = {"uid": 2, "name": "pose", "kind": "Position"}
        assert first["sensors"] == [
            {"uid": 1, "name": "near", "kind": "Radius", "radius": 2},
            {"uid": 1, "name": "cone", "kind": "FieldOfView", "radius": 3, "angle": pi / 2},
            {"uid": 1, "name": "beam", "kind": "Ray", "length": 4},
            {"uid": 1, "name": "range", "kind": "Distance", "target_uid": 2},
            {"uid": 1, "name": "touch", "kind": "Contact"},
            {"uid": 1, "name": "speed", "kind": "Velocity"},
            {"uid": 1, "name": "pose", "kind": "Orientation"},
            pose,
        ]
        assert last["sensors"] == [pose]
        public = json.dumps([replay.scene, first, last, replay.events(1), replay.logs(1)])
        assert "secret" not in public and "716341" not in public and "private" not in public


@pytest.mark.parametrize(
    ("models", "error"),
    [
        ({"Missing": "missing.glb"}, "Missing"),
        ({"Agent": {"primitive": "sphere"}}, "публичная позиция"),
        ({"Cart": "  "}, "GLB"),
        ({"Cart": None}, "models.Cart"),
        ({"Cart": {"primitive": "cube"}}, "primitive"),
        ({"Cart": {"primitive": "ring", "color": "red"}}, "color"),
        ({"Cart": {"primitive": "box", "size": [1, 0, 1]}}, "size"),
        ({"Cart": {"primitive": "line", "size": [1, True, 1]}}, "size"),
        ({"Cart": {"primitive": "cone", "size": [1, 2]}}, "size"),
        ({"Cart": {"parts": []}}, "parts"),
        ({"Cart": {"parts": [{"parts": []}]}}, "неизвестные параметры"),
        ({"Cart": {"parts": [{"primitive": "box", "offset": [0, nan, 0]}]}}, "offset"),
        ({"Cart": {"parts": [{"primitive": "box", "rotation": [inf, 0, 0]}]}}, "rotation"),
    ],
)
def test_invalid_models_are_rejected_before_publication(tmp_path, models, error):
    path = tmp_path / "invalid.svr"
    with pytest.raises(ValueError, match=error):
        run_track(models, path)
    assert not path.exists()
