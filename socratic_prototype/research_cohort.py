"""Explicit analysis cohort; historical observations and classifications stay intact."""
from collections import Counter
from .records import require
EXCLUDED=('E002','E003')
PROFILES={'MAB-specialised':20,'TBS-specialised':23,'Dual-regime':10,'Low-expression':7}


def select(actors,cohort):
    require(cohort in ('all','common60'),'Unknown research cohort')
    if cohort=='all':return actors
    result=[a for a in actors if a['provenance']['source_id'] not in EXCLUDED]
    require(len(result)==60 and dict(Counter(a['original_profile'] for a in result))==PROFILES,'Common-60 registry differs')
    return result


def evidence(observations):
    actual={sid:sum(r['choice'] is None and not r['timed_out'] for r in rows) for sid,rows in observations['TBS'].items()}
    missing={sid:n for sid,n in actual.items() if n}
    require(missing=={'E002':67,'E003':71},'Historical missing-choice audit differs')
    return {'excluded_source_ids':list(EXCLUDED),'historical_unknown_choices':missing,
        'reason':'Participant-level exclusion for concentrated unresolved TBS choice logging; same cohort in both tasks for paired analyses.',
        'retained_actors':60,'retained_tbs_trials':11520,'retained_tbs_unknown_choices':sum(n for sid,n in actual.items() if sid not in EXCLUDED),
        'profiles':PROFILES,'classification':'Original supplied labels and continuous scores retained; no restandardization or new profile fit.',
        'limits':'Exclusion does not recover unrecorded pairs or validate actor fidelity. SSF/AE balance and unchanged refitted profile solution are colleague-reported, not independently recomputed here.'}
