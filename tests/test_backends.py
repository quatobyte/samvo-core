import pytest

from samvo import Agent, Module, System
from samvo.backends import (
    BackendRegistry,
    Body2D,
    Body3D,
    Capabilities,
    KinematicBackend,
    NodeBackend,
    SimulationBackend,
    Walker,
    registry,
)
from samvo.core import simulate


class Scene(Module):
    def setup(self, world):
        self.world = world
        self.item = world.spawn(world.capabilities.model)


def test_nodes_only_and_same_module_with_kinematic(monkeypatch):
    calls = []
    step = KinematicBackend.step

    def count(self, world, dt):
        calls.append(world.clock.k)
        step(self, world, dt)

    monkeypatch.setattr(KinematicBackend, "step", count)
    scene = Scene()
    graph = registry.create("nodes", {"physics_hz": 4, "transitions": [2, 0, 1]}, 4)
    result = simulate(
        scene,
        graph,
        physics_hz=4,
        steps=2,
        seed=42,
        entities=[{"type": "Walker", "fields": {"node": 1}}],
    )
    assert calls == []
    assert result["entities"] == [{"uid": 1, "node": 2}, {"uid": 2, "node": 1}]
    assert scene.world.query(Walker).node.tolist() == [2, 1]
    assert not hasattr(scene.world, "position")
    assert not hasattr(scene.item, "position") and not hasattr(scene.item, "force")
    simulate(scene, registry.create("kinematic", {"dimensions": 2}, 4), physics_hz=4, steps=2)
    assert calls == [0, 1] and isinstance(scene.item, Body2D)


def test_custom_registry_rejects_duplicate_and_unknown_names():
    custom = BackendRegistry()
    custom.register("graph", NodeBackend)
    with pytest.raises(ValueError, match="graph"):
        custom.register("graph", KinematicBackend)
    with pytest.raises(ValueError, match="kinematic"):
        custom.create("kinematic", {}, 1)
    graph = custom.create("graph", {"physics_hz": 2, "transitions": [1, 0]}, 2)
    assert simulate(Scene(), graph, physics_hz=2, steps=1)["entities"][0]["node"] == 1


def test_incompatible_clock_or_model_before_setup():
    backend = NodeBackend({"physics_hz": 5, "transitions": [0]})
    scene = Scene()
    with pytest.raises(ValueError, match="physics_hz"):
        simulate(scene, backend, physics_hz=4, steps=1)
    scene.entity_types = [Body3D]
    with pytest.raises(ValueError, match="Body3D"):
        simulate(scene, backend, physics_hz=5, steps=1)
    assert not hasattr(scene, "world")


def test_node_outside_graph_rejected_before_first_step():
    backend = NodeBackend({"physics_hz": 5, "transitions": [0]})
    scene = Scene()
    with pytest.raises(ValueError, match="node"):
        simulate(
            scene,
            backend,
            physics_hz=5,
            steps=1,
            entities=[{"type": "Walker", "fields": {"node": 1}}],
        )
    assert scene.world.clock.k == 0


@pytest.mark.parametrize("limit", [None, 3])
def test_fixed_backend_capacity_must_cover_world_limit(limit):
    class Fixed(SimulationBackend):
        capabilities = Capabilities(capacity=2)

        def step(self, world, dt):
            pytest.fail("Запуск с несовместимым пулом")

    scene = Scene()
    scene.max_entities = limit
    with pytest.raises(ValueError, match="max_entities"):
        simulate(scene, Fixed(), physics_hz=1, steps=1)
    assert not hasattr(scene, "world")


@pytest.mark.parametrize("failure", [None, "initialize", "update", "step", "shutdown"])
def test_backend_encloses_systems_and_preserves_first_failure(failure):
    events = []

    class Probe(System):
        def initialize(self, world):
            events.append("system init")

        def update(self, world, dt):
            if failure == "update":
                raise RuntimeError("update")

        def shutdown(self, world):
            events.append("system stop")

    class Adapter(SimulationBackend):
        capabilities = Capabilities()

        def initialize(self, world):
            events.append("backend init")
            assert world.get(1).uid == 1
            if failure == "initialize":
                raise RuntimeError("initialize")

        def step(self, world, dt):
            if failure == "step":
                raise RuntimeError("step")

        def shutdown(self, world):
            events.append(("backend stop", world.clock.k))
            if failure:
                raise RuntimeError("shutdown")

    class Demo(Module):
        systems = [Probe]

        def setup(self, world):
            world.spawn(Agent)

    if failure:
        with pytest.raises(RuntimeError) as caught:
            simulate(Demo(), Adapter(), physics_hz=2, steps=1)
        assert caught.value.args == (failure,)
        if failure in ("update", "step"):
            assert any("Adapter.shutdown" in note for note in caught.value.__notes__)
    else:
        simulate(Demo(), Adapter(), physics_hz=2, steps=1)
    if failure == "initialize":
        assert events == ["backend init"]
    else:
        k = 0 if failure in ("update", "step") else 1
        assert events == ["backend init", "system init", "system stop", ("backend stop", k)]
