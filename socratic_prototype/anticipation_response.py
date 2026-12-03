"""Private execution of declared cue-response hypotheses, after policy selection.

The assistant's anticipation module never calls this execution interface.
The participant distribution supplied here is not an input to the forecast,
focus, criterion, reasoning graph or delivery gate.
"""
import math
from .anticipation import ARMS, SCENARIOS, signal_for


def response_target(base,decision,arm,scenario,strength=.5):
    if arm not in ARMS or scenario not in SCENARIOS:raise ValueError('Unknown experimental condition')
    if scenario=='ignored':return dict(base)
    pair=decision['pair'];q={a:0. for a in base}
    if arm=='direct':
        chosen=decision['recommendation'] if scenario=='review' else min(pair,key=lambda a:(decision['quality'][a],a))
        q[chosen]=1.;return q
    sign=1 if scenario=='review' else -1
    signal=signal_for(decision,arm)
    weights={a:max(1e-12,base[a])*math.exp(sign*strength*signal[a]) for a in pair}
    total=sum(weights.values());q.update({a:v/total for a,v in weights.items()});return q
