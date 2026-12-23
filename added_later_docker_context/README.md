# Added later: context saved before removing Docker

**This folder is not part of the submitted project.** It was added in December 2026, after the project was over, to keep the remaining code and context from the Docker container (ROS 2 Jazzy, Ubuntu 24.04) so that the container could be deleted.

The submitted project is everything outside this folder, as of commit `18b8dd4` (19 July 2026). None of those files were changed when this folder was added.

## What is here

- `sor_ws/`: session 1, robot model and launch files
- `sensors_and_perception/`: cameras, sensors, YOLO detection, ball chasing
- `Session5/`: mapping, localisation and navigation
- `analysis_results.md`: report on the final project's algorithms and tuning. Its links point to paths inside the old container; the same scripts are in `scripts/` at the top of this repository.
- `environment/`: package versions installed in the container (apt and pip)

`COLCON_IGNORE` keeps `colcon build` from building these session packages with the main project.

## Starter code

The session folders contain starter code by other authors, with changes on top:

- https://github.com/Saarthak43/sor-ros-session1
- https://github.com/sachinmandal3580-rgb/sensors_and_perception
- https://github.com/RRoy4/Session5

Left out: build output, tutorial images and the `yolov8s.pt` model weights.
