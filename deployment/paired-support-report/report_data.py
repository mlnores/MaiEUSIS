"""Read verified immutable studies and extract compact paired outcome records."""
import ast
import gzip
import hashlib
import json
from pathlib import Path

CONDITIONS=('A','C','D','E','F')
PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
PAIRS=(('C','A'),('D','A'),('E','A'),('F','A'),('E','C'),('F','D'),('C','D'),('E','F'),('E','D'),('F','C'))


def require(value,message):
    if not value:raise ValueError(message)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seal(value):return {**value,'sha256':digest(value)}


def checked(value):
    require(value['sha256']==digest({k:v for k,v in value.items() if k!='sha256'}),'Broken receipt seal')
    return value


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def source(root):
    root=Path(root).resolve();m=checked(read(root/'manifest.json'));v=checked(read(root/'VERIFICATION.json'))
    status=read(root/'status.json')
    require(status['status']=='complete' and status['verified'] and not m['engineering'],'Complete scientific source required')
    require(v['verified'] and v['manifest_sha256']==m['sha256'] and v['full_jobs_replayed']==360,'Every source job must have been replayed')
    for name,value in v['files_sha256'].items():require(sha(root/name)==value,'Changed verified file '+name)
    return {'root':str(root),'manifest':m,'verification':v,'summary':checked(read(root/'summary.json')),
            'participants':read(root/'inputs/participants.json')}


def runtime_signature(implementation):
    if all(k in implementation for k in ('runtime','scripts','packages','python')):return implementation
    found=[]
    for v in implementation.values():
        if isinstance(v,dict):
            result=runtime_signature(v)
            if result is not None:found.append(result)
    if not found:return None
    require(all(x==found[0] for x in found),'Conflicting runtime snapshots')
    return found[0]


def compatible(mab,tbs):
    a,b=(s['manifest']['configuration'] for s in (mab,tbs))
    require(a['ids']==b['ids'] and len(a['ids'])==60 and a['repeats']==b['repeats']==6,'Same ordered60 and six repeats required')
    require(a['seed']==b['seed']=='proactive-style-20261203-v1','Random namespaces differ')
    require(a['settings']==b['settings'],'Response/budget settings differ')
    runtime_a=runtime_signature(mab['manifest']['implementation']);runtime_b=runtime_signature(tbs['manifest']['implementation'])
    require(runtime_a is not None and runtime_a==runtime_b,'Actor/task runtime differs')
    processing=[]
    for source,name in ((mab,'proactive-style-pilot/proactive_policy.py'),(tbs,'proactive-tbs-style/tbs_policy.py')):
        tree=ast.parse((Path(source['root'])/'provenance/package/deployment'/name).read_text())
        processing.append(ast.dump(next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Processing'),include_attributes=False))
    require(processing[0]==processing[1],'Recipient processing implementations differ')
    helper='provenance/package/deployment/participant-reconsideration/participant_response.py'
    require(sha(Path(mab['root'])/helper)==sha(Path(tbs['root'])/helper),'Own-evidence/context helper differs')
    require(mab['participants']==tbs['participants'],'Cohort/profile metadata differ')
    files={}
    for name in ('participants.json','private.json','public.json','observers.json'):
        left=Path(mab['root'])/'inputs'/name;right=Path(tbs['root'])/'inputs'/name
        require(sha(left)==sha(right),'Participant/observer input differs: '+name);files[name]=sha(left)
    require(set(p['original_profile'] for p in mab['participants'])==set(PROFILES),'Unexpected profiles')
    return {'same_people':60,'repetitions':6,'same_namespace':a['seed'],'same_response_settings':a['settings'],
            'identical_input_sha256':files,'same_actor_task_runtime':True,'same_recipient_processing_AST':True,
            'same_own_evidence_context_helper':True,
            'MAB_observer':'combined_always','MAB_generator':'score_moderate',
            'TBS_observer':'current contextual','TBS_generator':'state_ridge10',
            'TBS_personal_delivery':'proactive; old scheduled arms retained as historical sensitivity'}


def compact(session,task):
    metrics=session['metrics'];score=metrics['score']
    if task=='MAB':
        require(abs(score-round(score))<1e-8,'Nonintegral MAB reward')
        primary=round(score);tenths=None
        require(session['generator']=='score_moderate' and session['observer']=='combined_always','Wrong MAB actor/observer')
    else:
        primary=round(metrics['primary']*24);tenths=round(score*10)
        require(abs(metrics['primary']-primary/24)<1e-12 and abs(score-tenths/10)<1e-8,'Unexpected TBS endpoint units')
    require(len(session['trials'])==(200 if task=='MAB' else 192),'Incomplete source session')
    return {'primary':primary,'score_tenths':tenths,'signature':session['signature'],
            'prompts':session['exposure']['prompts'],'sum_strength':session['exposure']['sum_strength'],
            'sum_tv':session['exposure']['sum_tv']}


def extract(payload):
    kind,root,who,repeat,manifest_hash,expected=payload
    raw=(Path(root)/'jobs'/f'{who}-r{repeat}.json.gz').read_bytes()
    require(hashlib.sha256(raw).hexdigest()==expected,'Changed source job bytes')
    # The complete checkpoint was already numerically verified and its exact
    # compressed bytes are checked above. Avoid reserialising all evaluator data.
    saved=json.loads(gzip.decompress(raw));require(saved['manifest_sha256']==manifest_hash,'Wrong source job scope')
    result={'participant':who,'repeat':repeat,'source':kind,'cells':{}}
    for session in saved['result']['sessions']:
        name=session['case']['id']
        if kind=='MAB':
            key=('MAB/' if session['task']=='MAB' else 'TBS_scheduled/')+name
            if session['task']=='TBS' and name not in CONDITIONS:continue
            result['cells'][key]=compact(session,session['task'])
        else:
            result['cells']['TBS_'+session['observer']+'/'+name]=compact(session,'TBS')
    for c in CONDITIONS:
        require(('MAB/' if kind=='MAB' else 'TBS_current/')+c in result['cells'],'Missing primary condition')
    return result
