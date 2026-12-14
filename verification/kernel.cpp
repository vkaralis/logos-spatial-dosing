// Integer synthesis and residual check. Every input Fourier array uses the
// unnormalised synthesis convention. All fixed-point multiplications truncate.
#ifdef NDEBUG
#error "Verification requires active C++ assertions. Compile without NDEBUG."
#endif
#include <cstdint>
#include <cassert>
#include <vector>
#include <algorithm>
#include <cstdlib>
using I = int64_t;
using H = __int128;
using namespace std;
constexpr I S=I(1)<<56;
struct C{I x,y;};
I mag(I a){return a<0?-a:a;}
C mul(C a,C b){return {I((H(a.x)*b.x-H(a.y)*b.y)/S),I((H(a.y)*b.x+H(a.x)*b.y)/S)};}
void synth(vector<C>& f,int n,const C* root){
 H sum=0;
 for(C a:f)sum+=mag(a.x)+mag(a.y);
 assert(sum<100*H(S));
 vector<C> line(n);
 for(int axis=0;axis<2;axis++){
  int s=axis?n:1;
  for(int h=0;h<n;h++){
   int off=axis?h:h*n;
   for(int i=0,j=0;i<n;++i){
    line[j]=f[off+i*s];
    int bit=n/2;
    for(;bit&&(j&bit);bit>>=1)j^=bit;
    j^=bit;
   }
   for(int len=2;len<=n;len*=2)
    for(int k=0;k<n;k+=len)
     for(int j=0;j<len/2;++j){
      C a=line[k+j],b=mul(line[k+j+len/2],root[j*(n/len)]);
      line[k+j]={a.x+b.x,a.y+b.y};line[k+j+len/2]={a.x-b.x,a.y-b.y};
     }
   for(int i=0;i<n;++i)f[off+i*s]=line[i];
  }
 }
}
I times(I a,I b){return I(H(a)*b/S);}
I gate(I c,int chi,int power){
 H a=chi*H(S)/1000,b=c;
 for(int k=0;k<(power==8?3:2);k++){a=a*a/S;b=b*b/S;}
 assert(a>0 && b>=0);
 return I(a*S/(a+b));
}
I rootceil(H a){
 I x=0;
 for(I step=S;step;step/=2)if(H(x+step)*(x+step)<=a)x+=step;
 return x+(H(x)*x<a);
}
extern "C" void grid(int n,int D,I l,int chi,int power,const C* roots,const C* xcoef,const C* ap,I* out){
 assert((chi==180 && power==8) || (D==2 && l==500000 &&
    ((power==8 && (chi==162 || chi==198 || chi==350)) || (power==4 && (chi==180 || chi==350)))));
 int nn=n*n;assert(n<=2048 && D>=0 && D<=2 && l>=0 && l<=15000000);
 vector<C> x(xcoef,xcoef+nn),u(nn),a(ap,ap+nn),b(nn);
 for(int i=0;i<n;i++)for(int j=0;j<n;j++){
  int h=i*n+j,m=i<=n/2?i:i-n,k=j<=n/2?j:j-n;
  assert((!x[h].x&&!x[h].y)||(m && k && abs(m)<=40 && abs(k)<=22));
  C X=x[h],A=a[h];
  assert(x[((n-i)%n)*n+j].x==X.x&&x[((n-i)%n)*n+j].y==X.y);
  assert(x[i*n+(n-j)%n].x==X.x&&x[i*n+(n-j)%n].y==-X.y);
  assert(a[((n-i)%n)*n+j].x==A.x&&a[((n-i)%n)*n+j].y==A.y);
  assert(a[i*n+(n-j)%n].x==A.x&&a[i*n+(n-j)%n].y==-A.y);
  H m1=80+m*m;
  u[h]={I((m1*X.x-20*H(k)*X.y)/80),I((m1*X.y+20*H(k)*X.x)/80)};
  H d=1+D*m*m, ra=d*A.x-2*H(k)*A.y, rb=d*A.y+2*H(k)*A.x;
  assert(-50*H(S)<ra&&ra<50*H(S)&&-50*H(S)<rb&&rb<50*H(S));
  b[h]={I(ra),I(rb)};
 }
 synth(x,n,roots);synth(u,n,roots);synth(a,n,roots);synth(b,n,roots);
 I xmax=0,umax=0,rmax=0; H obj=0,sum=0;
 for(int i=0;i<n;i++)for(int j=0;j<n;j++){
  int h=i*n+j;
  I X=x[h].x,A=a[h].x;
  xmax=max(xmax,mag(X));umax=max(umax,mag(u[h].x));
  assert(mag(X)<S&&A>0&&A<S);
  assert(H(100)*(S+X)<=H(191)*S);
  I beta=(60*S+15*roots[i].x)/100;
  I fx=S+times(X,beta-X/5);
  I hh=gate(S+X,chi,power)-gate(S,chi,power);
  I res=b[h].x-3*S/10+X/5-I(H(l)*times(hh,S-A)/1000000);
  assert(mag(res)<S/1000); rmax=max(rmax,mag(res));
  sum+=H(res)*res;obj+=times(fx,A);
 }
 out[0]=xmax;out[1]=umax;out[2]=I(obj/nn);out[3]=rootceil(sum/nn+1);out[4]=rmax;
}
