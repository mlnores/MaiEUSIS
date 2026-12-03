/* Score-only calibration simulator. The policy sees Q/member memory, never
   unchosen payoffs. Environment payoff table supplies ONLY the chosen reward. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
static int age_code(int a){return a>=16?5:a>=8?4:a>=4?3:a==3?2:a==2?1:0;}
void score_grid(int n,int candidates,const double *u,const int16_t *payoff,const uint8_t *miss,const double *p,const double *theta,const int32_t *anchors,const double *weights,double *out,int8_t *choices){
    for(int c=0;c<candidates;c++)for(int r=0;r<n;r++){
        double q[6]={0.},counts[6]={0.},previous_reward=0.;int previous=-1,last[6]={0},masks[3]={0},ages[3]={0},members[3][6]={{0}};double score=0.;
        for(int t=1;t<=200;t++){
            double logits[6],novelty[6],mean=0.,maximum=-1e300,prob[6],den=0.;
            for(int a=0;a<6;a++){novelty[a]=1/sqrt(1+counts[a]);mean+=novelty[a]/6;}
            for(int a=0;a<6;a++){
                logits[a]=p[2]*q[a]+p[5]*(novelty[a]-mean);if(a==previous)logits[a]+=p[3]+p[4]*previous_reward/2;
                for(int k=0;k<3;k++)if(masks[k]&(1<<a)){logits[a]+=theta[k];int code=age_code(ages[k]);if(code)logits[a]+=theta[3+k*5+code-1];int run=members[k][a];if(run)logits[a]+=theta[18+k*6+(run>0?run-1:-run+2)];}
                if(logits[a]>maximum)maximum=logits[a];
            }
            for(int a=0;a<6;a++){prob[a]=exp(logits[a]-maximum);den+=prob[a];}
            double cumulative=0.,draw=u[r*200+t-1];int chosen=5;
            for(int a=0;a<6;a++){cumulative+=(1-weights[c])*prob[a]/den+(a==anchors[c]?weights[c]:0.);if(draw<cumulative){chosen=a;break;}}
            int missing=miss[r*200+t-1];int gain=missing?-200:payoff[(r*200+t-1)*6+chosen];score+=gain;if(choices)choices[(c*n+r)*200+t-1]=missing?-1:chosen;
            for(int a=0;a<6;a++)counts[a]*=.98;
            if(missing){previous=-1;previous_reward=0.;for(int a=0;a<6;a++)last[a]=0;for(int k=0;k<3;k++){masks[k]=ages[k]=0;for(int a=0;a<6;a++)members[k][a]=0;}continue;}
            double reward=gain/100.,delta=reward-q[chosen];q[chosen]+=(delta>=0?p[0]:p[1])*delta;counts[chosen]+=1;previous=chosen;previous_reward=reward;last[chosen]=t;
            int order[6],used[6]={0},available=0;
            for(int rank=0;rank<6;rank++){int best=-1;for(int a=0;a<6;a++)if(!used[a]&&last[a]>0&&last[a]>=t-19&&(best<0||last[a]>last[best]))best=a;if(best<0)break;order[available++]=best;used[best]=1;}
            int bits=0;for(int k=0;k<3;k++){
                int next=0;if(available>=k+1){bits|=1<<order[k];next=bits;}
                if(next!=masks[k]||next==0){ages[k]=next?1:0;for(int a=0;a<6;a++)members[k][a]=0;}else ages[k]++;
                masks[k]=next;if(next){int sign=(gain>0)-(gain<0),old=members[k][chosen];members[k][chosen]=sign==0?0:((old>0)-(old<0))==sign?sign*(abs(old)<3?abs(old)+1:3):sign;}
            }
        }
        out[c*n+r]=score;
    }
}
