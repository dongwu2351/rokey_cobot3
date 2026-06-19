from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})     # 1. Application

import numpy as np
import time
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid

world = World(stage_units_in_meters=1.0)                # 2. World
stage = omni.usd.get_context().get_stage()              # 3. Stage

cube_prim1 = DynamicCuboid(                              # 4. Prim
    prim_path="/World/Cube1",
    name="cube1",
    position=np.array([-1.0, 0.0, 0.5]),
    scale=np.array([0.15, 0.15, 0.15]),
    color=np.array([1.0, 0.0, 0.0]),
)

cube_prim2 = DynamicCuboid(                              # 4. Prim
    prim_path="/World/Cube2",
    name="cube2",
    position=np.array([0.0, 0.0, 0.5]),
    scale=np.array([0.15, 0.15, 0.15]),
    color=np.array([0.0, 1.0, 0.0]),
)

cube_prim3 = DynamicCuboid(                              # 4. Prim
    prim_path="/World/Cube3",
    name="cube3",
    position=np.array([1.0, 0.0, 0.5]),
    scale=np.array([0.15, 0.15, 0.15]),
    color=np.array([0.0, 0.0, 1.0]),
)



world.scene.add_default_ground_plane()                  # 5. Scene
world.scene.add(cube_prim1)
world.scene.add(cube_prim2)
world.scene.add(cube_prim3)

world.reset()
step_count=0

while simulation_app.is_running():                      # 6. Simulation
    world.step(render=True)
    time.sleep(0.01)
    step_count+=1
    if step_count%100==0:
    	print('step: ', step_count)

simulation_app.close()
