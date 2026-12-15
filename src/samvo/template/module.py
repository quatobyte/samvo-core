from samvo import Entity, Module, World


class Demo(Module):
    def setup(self, world: World) -> None:
        world.spawn(Entity, position=(0, 0, 0), velocity=(1, 0, 0))
