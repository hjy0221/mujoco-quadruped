from quadbook import model_path
from train_lib import *
from stable_baselines3.common.vec_env import VecEnvWrapper
import torch
torch.set_num_threads(1)
rough=str(model_path().with_name("quadruped_rough.xml"))
dest=OUT/"rough_v1"
dest.mkdir(exist_ok=True)
class Scale(VecEnvWrapper):
    def reset(self): return self.venv.reset()
    def step_wait(self):
        o,r,d,i=self.venv.step_wait()
        return o,r/self.scale,d,i
if __name__=="__main__":
    from quadbook import model_path
    raw=make_envs(4,561,False,model_file=rough,v_target=.61,reward_weights=dict(W_FULL,track=1.6,heading=1.4,attitude=1.5,forward=.3))
    norm=VecNormalize.load(str(CH12/"C_curriculum_6M_vecnormalize.pkl"),raw)
    norm.training=False
    norm.norm_reward=False
    env=Scale(norm)
    env.scale=float(np.sqrt(norm.ret_rms.var+1e-8))
    p=PPO.load(CH12/"C_curriculum_6M.zip",env=env,device="cpu",n_steps=512,n_epochs=6,batch_size=256,seed=561,learning_rate=.00018)
    print(env.scale,p.policy.log_std.detach(),p.lr_schedule(1))
    for j in range(1,5):
        p.learn(16384,reset_num_timesteps=False)
        p.save(dest/f'p{j}')
        print('saved',j)
    env.close()
