from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

import numpy as np
import time
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid

world = World(stage_units_in_meters=1.0)

cube_prim1 = DynamicCuboid(
    prim_path="/World/Cube1",
    name="cube1",
    position=np.array([-1.0, 0.0, 0.5]),
    scale=np.array([0.15, 0.15, 0.15]),
    color=np.array([1.0, 0.0, 0.0]),
)

world.scene.add_default_ground_plane()
world.scene.add(cube_prim1)

world.reset()

step_count = 0

while simulation_app.is_running():

    world.step(render=True)
    time.sleep(0.01)

    step_count += 1

    if step_count % 100 == 0:
        print("step:", step_count)

    if step_count >= 300:
        print("300 step 도달!")

        cube_prim1.set_world_pose(
            position=np.array([-1.0, 0.0, 1.5])
        )

        step_count = 0

simulation_app.close()
