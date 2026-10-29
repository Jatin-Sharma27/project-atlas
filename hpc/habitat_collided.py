"""Where does habitat-sim 0.3.3 report collisions? Prints the relevant source lines (login node, no GPU)."""
import inspect

import habitat_sim

src = inspect.getsource(habitat_sim.Simulator.step)
print("habitat_sim", habitat_sim.__version__, "from", habitat_sim.__file__)
for i, line in enumerate(src.splitlines()):
    if "collided" in line or "def step" in line or "return" in line:
        print(f"{i:4d}: {line}")
print("previous_step_collided attr:", hasattr(habitat_sim.Simulator, "previous_step_collided"))
