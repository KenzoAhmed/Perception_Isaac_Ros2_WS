import numpy as np
from src.utils.cone_types import ConeTypes
from src.full_pipeline.full_pipeline import PathPlanner, ParametersState

def main():
    pathPlanner = PathPlanner(ParametersState())
    
    cones = [np.zeros((0, 2)) for _ in ConeTypes]
    # Add 3 blue cones (left)
    cones[ConeTypes.BLUE] = np.array([
        [1.0, 1.0],
        [2.0, 1.0],
        [3.0, 1.0]
    ])
    # Right cones are empty (0 cones)
    
    vehiclePosition = np.array([0.0, 0.0])
    vehicleDirection = 0.0
    
    try:
        path = pathPlanner.calculatePathInGlobalFrame(cones, vehiclePosition, vehicleDirection)
        print("Path calculated successfully:", path)
    except Exception as e:
        print("Error during calculation:")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
