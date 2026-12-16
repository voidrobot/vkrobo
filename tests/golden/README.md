# Golden Fixtures (`v0.9.0` Parity Oracle)

Immutable binary golden fixtures and dump scripts generated from upstream cuRobo `v0.9.0` (`42498cf`) on host CUDA.

- Shared by both host (`vkrobo-dev:jazzy`) and Arduino VENTUNO Q (`ventuno-q`) `ctest` verification suites.
- Keep tracked fixtures compact (small binary tensors for FK, Jacobian, Self-Collision, Scene, 1-step IK/TrajOpt/MPC). Do not commit large `rosbag` recordings or multi-hundred-MB datasets here.
