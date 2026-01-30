#include <algorithm>
#include <cmath>
using namespace std;
struct Band { double low,high,a,b; };
constexpr Band bands[]={{-.2,0,.075,.075},{0,.25,.35,.1},{.25,.5,.2,.0625},{.5,.8,.125,0}};
double radius(Band b,double h){return b.a+(h-b.low)*(b.b-b.a)/(b.high-b.low);}
extern "C" double conflict(double x,double y,int sign){
    double d=-1;
    for(auto a:bands) for(auto b:bands){
        double l=max(a.low,y+(sign==1? b.low:-b.high));
        double h=min(a.high,y+(sign==1? b.high:-b.low));
        if(l>h) continue;
        for(double z:{l,h}) d=max(d,min(h-l,radius(a,z)+radius(b,sign*(z-y))-abs(x)));
    }
    return d;
}
extern "C" double cost(double *v){
    double area=v[0]*v[3]-v[1]*v[2], penalty=0;
    if(area<.48)return 2-area;
    for(int i=-3;i<=3;i++)for(int j=-3;j<=3;j++)for(int k=0;k<2;k++){
        if(!k&&(i<0||(i==0&&j<=0)))continue;
        double x=i*v[0]+j*v[2]+k*v[4],y=i*v[1]+j*v[3]+k*v[5];
        if(abs(x)>.71||abs(y)>1.61)continue;
        penalty+=max(0.,conflict(x,y,k?-1:1)+.00001);
    }
    return area+10*penalty;
}
#include <random>
#include <vector>
struct Point {double x,y,a;};
extern "C" double squeeze(Point* p,int n,double angle,double size,int steps,int seed){
    mt19937 g(seed);
    uniform_real_distribution<double> u(-1,1);
    double cs=cos(angle),sn=sin(angle);
    double low[2][2]={{9,9},{9,9}},high[2][2]={{-9,-9},{-9,-9}};
    for(int k=0;k<2;k++)for(auto b:bands)for(double h:{b.low,b.high})for(int sign:{-1,1}){
        double x=sign*radius(b,h);
        double r[]={(cs*x-sn*h)*(1-2*k),(sn*x+cs*h)*(1-2*k)};
        for(int d=0;d<2;d++){low[k][d]=min(low[k][d],r[d]);high[k][d]=max(high[k][d],r[d]);}
    }
    auto span=[&](Point* q){
        double l=9,r=-9,b=9,t=-9;
        for(int i=0;i<n;i++){
            auto a=q[i];int k=a.a>0;
            double x=cs*a.x-sn*a.y,y=sn*a.x+cs*a.y;
            l=min(l,x+low[k][0]);r=max(r,x+high[k][0]);
            b=min(b,y+low[k][1]);t=max(t,y+high[k][1]);
        }
        return max(r-l,t-b)+.04*(r-l+t-b);
    };
    vector<Point> q(p,p+n);
    double best=span(p),now=best;
    for(int step=0;step<steps;step++){
        int i=g()%n; Point old=q[i],v=old;
        double temp=.03*exp(-7.*step/steps),move=(g()%5==0?.18:temp*6);
        v.x+=move*u(g);v.y+=move*u(g);
        if(g()%30==0){v.y+=v.a?-.6:.6;v.a=180-v.a;}
        bool ok=true;
        for(int j=0;j<n;j++)if(j!=i){
            double dx=q[j].x-v.x,dy=q[j].y-v.y;
            if(abs(dx)>.701||abs(dy)>1.601)continue;
            if(conflict(dx,dy*(v.a?-1:1),v.a==q[j].a?1:-1)>=-1e-8){ok=false;break;}
        }
        if(!ok)continue;
        q[i]=v;double val=span(q.data());
        if(val<best){best=val;copy(q.begin(),q.end(),p);}
        if(val<=now||exp((now-val)/temp)>(u(g)+1)/2)now=val;
        else q[i]=old;
    }
    return best;
}
