"""Set episode age and set-wide versus member-specific outcome memory."""
import math
import numpy as np
import mab_set_models as original

VARIANTS=('H','current_streak','duration','duration_streak','duration_member')
NEW_VARIANTS=VARIANTS[2:]
AGE_LABELS=('age1','age2','age3','age4to7','age8to15','age16plus')
EVENTS=original.EVENTS
fit=original.fit
probabilities=original.probabilities
require=original.require


def age_code(age):return 5 if age>=16 else 4 if age>=8 else 3 if age>=4 else 2 if age==3 else 1 if age==2 else 0


def names(variant):
    require(variant in VARIANTS,'Unknown duration policy')
    if variant in ('H','current_streak'):return original.names('H' if variant=='H' else 'streak')
    base=tuple(f'set{k}' for k in (1,2,3))+tuple(f'set{k}_{age}' for k in (1,2,3) for age in AGE_LABELS[1:])
    return base+tuple(f'set{k}_{"member_" if variant=="duration_member" else ""}{event}' for k in (1,2,3) for event in (() if variant=='duration' else EVENTS))


class Episodes:
    def __init__(self):self.base=original.Sets();self.ages=[0,0,0];self.members=np.zeros((3,6),dtype=np.int8)

    def predict(self,index):return {**self.base.predict(index),'ages':list(self.ages),'member_runs':self.members.tolist()}

    def observe(self,row,arms):
        old=list(self.base.masks);self.base.observe(row,arms);new=self.base.masks
        for k,mask in enumerate(new):
            if not mask:self.ages[k]=0;self.members[k,:]=0;continue
            changed=mask!=old[k];self.ages[k]=1 if changed else self.ages[k]+1
            if changed:self.members[k,:]=0
            a=arms.index(row['choice']);sign=int(np.sign(row['outcome']));run=int(self.members[k,a])
            self.members[k,a]=0 if not sign else sign*(min(3,abs(run)+1) if int(np.sign(run))==sign else 1)


def states(model,history):
    state=Episodes();out=[]
    for row in model.canonical(history):out.append(state.predict(row['index']));state.observe(row,model.ARMS)
    return out


def features(sequence,variant):
    if variant in ('H','current_streak'):return original.features(sequence,'H' if variant=='H' else 'streak')
    x=np.zeros((len(sequence),6,len(names(variant))))
    for i,state in enumerate(sequence):
        for k,(mask,age,run) in enumerate(zip(state['masks'],state['ages'],state['runs'])):
            code=age_code(age)
            for a in range(6):
                if not mask&(1<<a):continue
                x[i,a,k]=1
                if code:x[i,a,3+k*5+code-1]=1
                outcome=state['member_runs'][k][a] if variant=='duration_member' else run
                if variant!='duration' and outcome:x[i,a,18+k*6+abs(outcome)-1+(0 if outcome>0 else 3)]=1
    return x


def design(model,history,cutoff,p,variant):
    data=original.design(model,history,cutoff,p,'streak');sequence=states(model,history[:cutoff])
    require(all(a['masks']==b['masks'] and a['runs']==b['runs'] for a,b in zip(sequence,data['states'])),'Source set state changed')
    return {**data,'states':sequence,'x':features(sequence,variant)}


def scalar_trace(model,history,p,variant,theta):
    actor=model.Filter('H',p,model.GLOBAL_DEFAULT);episodes=Episodes();out=[]
    for row in model.canonical(history):
        pred=actor.predict(row['index']);state=episodes.predict(row['index']);shift=features([state],variant)[0]@np.asarray(theta);base=pred['choices'][0]
        if np.any(shift):logits=np.log(base)+shift;prob=np.exp(logits-logits.max());prob/=prob.sum()
        else:prob=base.copy()
        out.append({**state,'probabilities':prob.tolist(),'rt_location':p['rt_location']+p['rt_conflict']*(-float(prob@np.log(prob))/math.log(6)-.5)})
        episodes.observe(row,model.ARMS);actor.observe(row)
    return out
