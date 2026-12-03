/* Two-state forward likelihood/sensitivities. No reward/actor state is hidden here. */
#include <math.h>
#include <stddef.h>
#define D 9
#define K 17
static double sigmoid(double z){return z>=0 ? 1/(1+exp(-z)) : exp(z)/(1+exp(z));}
static double addlog(double a,double b){double m=fmax(a,b);return m+log(exp(a-m)+exp(b-m));}
/* feature rows: p0[6], habit[6], omission logit, mu, sigma, action,
   eligible, missed, timed, logrt =20. Parameters: globals6, person offsets3. */
double engagement(int n,int t,int kind,const double *data,const double *global,const double *person,double *grad,double *out){
    double total=0.;for(int i=0;i<n*D;i++)grad[i]=0.;
    for(int i=0;i<n;i++){
        double post=0.,dpost[D]={0.};const double *eta=person+i*3;
        for(int j=0;j<t;j++){
            const double *v=data+(i*t+j)*20;double x=j/199.-.5;
            double onset=sigmoid(global[0]+eta[0]+global[5]*x),rec=sigmoid(global[1]+eta[1]);
            double don[D]={0.},dr[D]={0.},dw[D]={0.};don[0]=don[6]=onset*(1-onset);don[5]=don[0]*x;dr[1]=dr[7]=rec*(1-rec);double w;
            if(kind==2){w=0.;onset=rec=0.;}
            else if(j==0){w=onset/(onset+rec);for(int d=0;d<D;d++)dw[d]=(rec*don[d]-onset*dr[d])/((onset+rec)*(onset+rec));}
            else {w=onset+(1-onset-rec)*post;for(int d=0;d<D;d++)dw[d]=don[d]+(1-onset-rec)*dpost[d]-post*(don[d]+dr[d]);}
            double q[2]={sigmoid(v[12]+eta[2]),sigmoid(v[12]+eta[2]+global[3])};
            if(kind==2)q[1]=q[0];double mu[2]={v[13]+(kind==2?global[4]:0.),v[13]+global[4]};
            double pc[2][6];for(int a=0;a<6;a++){pc[0][a]=v[a];pc[1][a]=(1-global[2])*v[a]+global[2]*(kind==1?v[6+a]:1./6.);}
            double lw[2]={log1p(-w),w>0?log(w):-1e300},dl[2][D];
            for(int d=0;d<D;d++){dl[0][d]=kind==2?0.:-dw[d]/(1-w);dl[1][d]=kind==2?0.:dw[d]/w;}
            int missed=(int)v[17],eligible=(int)v[16],timed=(int)v[18],action=(int)v[15];
            for(int z=0;z<2;z++){
                lw[z]+=missed?log(q[z]):log1p(-q[z]);dl[z][8]+=missed-q[z];if(z==1&&kind!=2)dl[z][3]+=missed-q[z];
            }
            double status=addlog(lw[0],lw[1]);
            if(!missed&&eligible){lw[0]+=log(pc[0][action]);lw[1]+=log(pc[1][action]);if(kind!=2)dl[1][2]+=((kind==1?v[6+action]:1./6.)-v[action])/pc[1][action];}
            double choice=addlog(lw[0],lw[1]);double before_rt=exp(lw[1]-choice);
            if(!missed&&timed){for(int z=0;z<2;z++){double err=v[19]-mu[z],sigma=v[14];lw[z]+=-v[19]-log(sigma)-.5*log(2*3.14159265358979323846)-.5*(err/sigma)*(err/sigma);if(z==1||kind==2)dl[z][4]+=err/(sigma*sigma);}}
            double joint=addlog(lw[0],lw[1]),posterior=exp(lw[1]-joint);post=posterior;total-=joint;
            for(int d=0;d<D;d++){double derivative=(1-posterior)*dl[0][d]+posterior*dl[1][d];grad[i*D+d]-=derivative;dpost[d]=posterior*(dl[1][d]-derivative);}
            if(out){double *r=out+(i*t+j)*K;r[0]=w;r[1]=post;r[2]=(1-w)*q[0]+w*q[1];double den=1-r[2];
                for(int a=0;a<6;a++)r[3+a]=((1-w)*(1-q[0])*pc[0][a]+w*(1-q[1])*pc[1][a])/den;
                r[9]=-status;r[10]=status-choice;r[11]=choice-joint;r[12]=mu[0];r[13]=mu[1];r[14]=onset;r[15]=rec;r[16]=before_rt;}
        }
    }
    return total;
}
