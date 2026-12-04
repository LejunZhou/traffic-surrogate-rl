"""Read-only diagnostics of completed cloud MPC results; no new solves or SUMO."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT/'m14/runs/imports/colab_mpc_20261009/mpc_projected_adam_colab_v6e_20261009'
OUT = ROOT/'_progress/figures/mpc_blocks_analysis_20261009'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    episodes, time_series = [], defaultdict(list)
    for f in sorted((RUN/'episodes').glob('*/result.json')):
        r = json.loads(f.read_text())
        trace = json.loads((f.parent/'trace.json').read_text())
        with np.load(f.parent/'rollout.npz', allow_pickle=False) as z:
            a = {k: z[k].astype(float) for k in z.files if k != 'meta'}
        assert len(trace) == 120 and [t['k'] for t in trace] == list(range(120))
        dx = float(a['x_grid'][1]-a['x_grid'][0])/1000
        road = a['density'].sum(0)*dx
        components = np.array([road.sum(), a['ramp_queue'].sum(), a['pending_mainline'].sum()])/120
        assert np.isclose(components.sum(),r['metrics']['tts_veh_h'],atol=1e-4)
        u = a['action_requested']
        assert np.allclose(u,[t['u0'] for t in trace],atol=1e-6)
        pred = np.array([t['predicted_first_outflow'] for t in trace])
        errors = pred-a['outflow_vph']
        assert all(len(t['plan']) == 120-t['k'] for t in trace)
        plans = [np.array(t['plan']) for t in trace]
        # Difference from the action proposed one solve earlier for this instant.
        revision = np.array([u[k]-plans[k-1][1] for k in range(1,120)])
        plan_tv = np.array([np.abs(np.diff(p)).sum() for p in plans])
        iterations = np.array([t['iterations'] for t in trace])
        gain = np.array([t['initial_cost']-t['best_cost'] for t in trace])
        row = {k:r[k] for k in ['id','variant','split','ensemble_seed','profile_index','sumo_seed']}
        row.update(tts=r['metrics']['tts_veh_h'],road_tts=components[0],ramp_tts=components[1],
                   upstream_tts=components[2],mean_action=float(u.mean()),
                   action_tv=float(np.abs(np.diff(u)).sum()),action_jump_fraction=float((np.abs(np.diff(u))>.2).mean()),
                   mean_abs_replan=float(np.abs(revision).mean()),replan_bias=float(revision.mean()),
                   mean_plan_tv=float(plan_tv.mean()),predicted_outflow_bias=float(errors.mean()),
                   predicted_outflow_mae=float(np.abs(errors).mean()),
                   breakdown=float(r['metrics']['breakdown']),jam_steps=r['metrics']['jam_steps'],
                   served=r['metrics']['served_veh'],final_queue=r['metrics']['final_queue'],
                   final_pending=r['metrics']['final_pending_mainline'],iterations=float(iterations.mean()),
                   iterations_first20=float(iterations[:20].mean()),iterations_last20=float(iterations[-20:].mean()),
                   solve_s=r['mean_solve_s'],mean_cost_gain=float(gain.mean()),
                   no_improvement_fraction=float((gain<1e-7).mean()),
                   budget_fraction=float(np.mean(['time_budget' in t['termination'] for t in trace])),
                   k0_initial_cost=trace[0]['initial_cost'],k0_best_cost=trace[0]['best_cost'],
                   k0_iterations=trace[0]['iterations'],k0_u0=u[0])
        for name,lo,hi in [('early',0,30),('middle',30,90),('late',90,120)]:
            row[name+'_action']=float(u[lo:hi].mean())
            row[name+'_outflow_bias']=float(errors[lo:hi].mean())
        episodes.append(row)
        key=(r['variant'],r['split'])
        for name,values in [('action',u),('action_change',np.r_[np.nan,np.abs(np.diff(u))]),('road',road),('ramp',a['ramp_queue']),('upstream',a['pending_mainline']),
                            ('outflow_error',errors),('iterations',iterations),('plan_tv',plan_tv),
                            ('real_outflow',a['outflow_vph']),('replan',np.r_[np.nan,revision])]:
            time_series[key+(name,)].append(values)
    assert len(episodes)==756
    metrics=[k for k in episodes[0] if k not in ['id','variant','split','ensemble_seed','profile_index','sumo_seed']]
    groups=[]
    for variant in ['free','blocks6']:
        for split in ['test','ood']:
            rr=[r for r in episodes if r['variant']==variant and r['split']==split]
            groups.append(dict(variant=variant,split=split,n=len(rr),means={k:float(np.mean([r[k] for r in rr])) for k in metrics}))
    pairs=[]
    lookup={(r['variant'],r['split'],r['ensemble_seed'],r['profile_index'],r['sumo_seed']):r for r in episodes}
    for b in [r for r in episodes if r['variant']=='blocks6']:
        f=lookup[('free',b['split'],b['ensemble_seed'],b['profile_index'],b['sumo_seed'])]
        assert abs(b['k0_initial_cost']-f['k0_initial_cost']) < 1e-3
        # The first decision is a matched state; later states are endogenous.
        tb=json.loads((RUN/'episodes'/b['id']/'trace.json').read_text())[0]
        tf=json.loads((RUN/'episodes'/f['id']/'trace.json').read_text())[0]
        assert tb['state'] == tf['state']
        pairs.append(dict(split=b['split'],ensemble_seed=b['ensemble_seed'],profile_index=b['profile_index'],
                          sumo_seed=b['sumo_seed'],tts_improvement=f['tts']-b['tts'],
                          k0_cost_improvement=f['k0_best_cost']-b['k0_best_cost'],
                          k0_iteration_difference=b['k0_iterations']-f['k0_iterations']))
    pair_summary={}
    for split in ['test','ood']:
        pp=[p for p in pairs if p['split']==split]
        d=np.array([p['tts_improvement'] for p in pp])
        by_profile=defaultdict(list)
        for p in pp:by_profile[p['profile_index']].append(p['tts_improvement'])
        pair_summary[split]=dict(n=len(pp),blocks_wins=int((d>1e-6).sum()),free_wins=int((d<-1e-6).sum()),
            ties=int((np.abs(d)<=1e-6).sum()),median_improvement=float(np.median(d)),
            profiles_blocks_better=int(sum(np.mean(v)>0 for v in by_profile.values())),profiles=len(by_profile),
            k0_mean_cost_improvement=float(np.mean([p['k0_cost_improvement'] for p in pp])),
            k0_blocks_lower_cost_fraction=float(np.mean([p['k0_cost_improvement']>1e-6 for p in pp])),
            k0_free_lower_cost_fraction=float(np.mean([p['k0_cost_improvement']<-1e-6 for p in pp])))
    output=dict(source=str(RUN),groups=groups,paired=pair_summary,episodes=episodes,pairs=pairs)
    (OUT/'analysis.json').write_text(json.dumps(output,indent=2)+'\n')
    colors={'free':'#D67737','blocks6':'#198D82'}
    fig,axes=plt.subplots(2,2,figsize=(11,7.2))
    ax=axes[0,0]
    x=np.arange(4);bottom=np.zeros(4)
    ordered=[next(g for g in groups if g['variant']==v and g['split']==s) for s in ['test','ood'] for v in ['free','blocks6']]
    for component,label,color in [('road_tts','Mainline','#57789E'),('ramp_tts','Ramp queue','#DEA267'),('upstream_tts','Upstream queue','#B4BBC4')]:
        vals=[g['means'][component] for g in ordered];ax.bar(x,vals,bottom=bottom,label=label,color=color);bottom+=vals
    ax.set_xticks(x,['ID\nFree','ID\n6 blocks','OOD\nFree','OOD\n6 blocks']);ax.set_ylabel('TTS (vehicle-hours)');ax.set_title('Where the TTS difference comes from');ax.legend(fontsize=8,loc='upper center',ncol=3);ax.set_ylim(0,100)
    time=np.arange(120)*.5
    for variant in ['free','blocks6']:
        for ax,name in [(axes[0,1],'action_change'),(axes[1,0],'outflow_error'),(axes[1,1],'iterations')]:
            values=np.concatenate([time_series[(variant,s,name)] for s in ['test','ood']],axis=0)
            start=1 if name=='action_change' else 0
            ax.plot(time[start:],np.mean(values[:,start:],axis=0),color=colors[variant],label='Free actions' if variant=='free' else 'Six blocks')
    axes[0,1].set_title('Changes between consecutive actions');axes[0,1].set_ylabel('Mean absolute action change');axes[0,1].legend()
    axes[1,0].set_title('One-step outflow prediction error');axes[1,0].set_ylabel('Predicted − measured (veh/h)');axes[1,0].axhline(0,color='gray',lw=.7)
    axes[1,1].set_title('Adam iterations per solve');axes[1,1].set_ylabel('Mean iterations')
    for ax in [axes[0,1],axes[1,0],axes[1,1]]:ax.set_xlabel('Episode time (minutes)');ax.grid(alpha=.2)
    fig.suptitle('Six-block versus free-action MPC: saved cloud evaluation',fontsize=14)
    fig.tight_layout();fig.savefig(OUT/'diagnosis.png',dpi=180);fig.savefig(OUT/'diagnosis.pdf');plt.close(fig)
    print(json.dumps(dict(groups=groups,paired=pair_summary),indent=2))

if __name__=='__main__':main()
