import time, json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
import mujoco
import mujoco.viewer
from quadbook import model_path
from train_lib import load_policy

policy, vec, env = load_policy("C_curriculum_6M", model_file=str(model_path().with_name("quadruped_rough.xml")))
folder = Path(__file__).parent/'out'/'rough_v1'
policy = PPO.load(folder/'p4.zip',device='cpu')
gain = json.loads((folder/'stable.json').read_text())['k']
print('PPO + 좌우 보폭 보정', gain)
try:
    obs = vec.reset()
    with mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False) as view:
        with view.lock():
            cam = view.cam
            cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            cam.trackbodyid = env.torso
            cam.distance, cam.azimuth, cam.elevation = 1.65, 115, -18
            cam.lookat[:] = env.data.xpos[env.torso]
        print("몸통 추적 시작 · 0.5배속")
        deadline = time.monotonic()
        count = 0
        while view.is_running():
            action, _ = policy.predict(obs, deterministic=True)
            correction = np.clip(gain*(env._yaw()+.55*env.data.qpos[1]),-.32,.32)
            action[0,1::3] += correction*np.cos(2*np.pi*env.gen.osc.theta)*np.array([1,-1,1,-1])
            obs, _, done, _ = vec.step(action)  # VecEnv automatically resets on episode end
            if done[0]:
                count += 1
                with view.lock():
                    view.cam.lookat[:] = env.data.xpos[env.torso]
                print(count, "회 완료 · 다음 보행 시작")
            view.sync()
            deadline = max(deadline + env.dt / 0.5, time.monotonic())
            time.sleep(max(0, deadline - time.monotonic()))
finally:
    vec.close()
