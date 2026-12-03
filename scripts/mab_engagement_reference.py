"""Independent probability-space two-state filter, used only for validation."""
import math
import numpy as np


def sigmoid(z):return 1/(1+math.exp(-z))


def trace(data,g,eta,kind):
    post=0.;records=[]
    for j,row in enumerate(data):
        base=row[:6];habit=row[6:12];q=np.array([sigmoid(row[12]+eta[2]),sigmoid(row[12]+eta[2]+g[3])]);mu=np.array([row[13],row[13]+g[4]])
        onset=sigmoid(g[0]+eta[0]+g[5]*(j/199-.5));rec=sigmoid(g[1]+eta[1]);w=onset/(onset+rec) if j==0 else (1-post)*onset+post*(1-rec)
        if kind==2:w=onset=rec=0.;q[:]=q[0];mu[:]=row[13]+g[4]
        state=np.array([1-w,w]);policies=np.stack([base,(1-g[2])*base+g[2]*(habit if kind==1 else np.ones(6)/6)])
        prob=np.sum((state*(1-q))[:,None]*policies,axis=0)/float(state@(1-q));omission=float(state@q)
        weights=state*(q if row[17] else 1-q);status=float(weights.sum());weights/=status;choice=1.
        if not row[17] and row[16]:weights*=policies[:,int(row[15])];choice=float(weights.sum());weights/=choice
        before_rt=float(weights[1]);logrt=0.
        if not row[17] and row[18]:
            x,sigma=row[19],row[14];logdensity=-x-math.log(sigma)-.5*math.log(2*math.pi)-.5*((x-mu)/sigma)**2;maximum=float(logdensity.max());weights*=np.exp(logdensity-maximum);mass=float(weights.sum());logrt=maximum+math.log(mass);weights/=mass
        post=float(weights[1]);records.append([w,post,omission,*prob,-math.log(status),-math.log(choice),-logrt,*mu,onset,rec,before_rt])
    return np.array(records)
