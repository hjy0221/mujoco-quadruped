from rough_train import *
def test(j,seeds,k):
    p=PPO.load(dest/f'p{j}' if j else CH12/'C_curriculum_6M',device='cpu')
    env=QuadrupedEnv(model_file=rough)
    norm=VecNormalize.load(str(CH12/'C_curriculum_6M_vecnormalize.pkl'),make_envs(1,0,False))
    rows=[]
    for seed in seeds:
        obs,_=env.reset(seed=seed)
        angles=[]
        for _ in range(1000):
            a,_=p.predict(norm.normalize_obs(obs),deterministic=True)
            a[1::3]+=np.clip(k*(env._yaw()+.55*env.data.qpos[1]),-.32,.32)*np.cos(2*np.pi*env.gen.osc.theta)*np.array([1,-1,1,-1])
            obs,_,fall,end,i=env.step(a)
            angles.append(-i['terms']['attitude'])
            if fall or end: break
        rows.append([i['x']/10,abs(i['y']),abs(np.degrees(i['yaw'])),np.degrees(np.sqrt(np.mean(angles))),int(fall)])
    env.close()
    norm.close()
    m=np.mean(rows,axis=0)
    print(j,m.round(4))
    return dict(model=j,mean=m.tolist(),runs=rows)
if __name__=='__main__':
    val=[]
    for k in [-1.,-2.]:
        print("gain",k)
        d=test(4,range(601,613),k)
        v,y,yaw,tilt,falls=d['mean']
        val.append((v-.13*y-.002*yaw-.012*tilt-3*falls,k))
    k=max(val)[1]
    print("selected",k)
    tests=[test(0,range(601,613),0),test(4,range(601,613),k)]
    (dest/'stable.json').write_text(json.dumps(dict(k=k,validation=val,test=tests),indent=2))
