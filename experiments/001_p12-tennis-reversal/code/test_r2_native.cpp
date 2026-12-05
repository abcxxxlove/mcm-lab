// Public integration test of the production recursion and ABI. The synthetic
// transition graph intentionally isolates scoring from the frozen score engine.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>

static int f22(int w,int n,int tau,int a,int b,int x,int y) {
    if (a+b!=w || std::min(a,b)<n) return -2;
    const int numerator=100*(x*b+y*a-a*b);
    return numerator>=tau*a*b ? 1 : numerator<=-tau*a*b ? -1 : 0;
}
static double sigma(double z) {
    if (z<0) { const double x=std::exp(z); return x/(1+x); }
    return 1/(1+std::exp(-z));
}
#include "exact_path.cc"

void check(int stop,double logit) {
    int origin=12, direction=1;
    std::array<int,13> pos{};
    std::array<int,12> y,serve,streak{},breaks{};
    y.fill(1);
    for (int j=0;j<12;++j) serve[j]=j%2;
    std::array<double,13> errors{},m{};
    std::array<int,20> arcs{};
    std::array<int,10> server{},breakers{};
    std::array<double,10> offset{},base{};
    std::array<double,8> theta{};
    for (int j=0;j<10;++j) {
        arcs[j*2]=arcs[j*2+1]=j+1==stop ? -1 : j+1;
        server[j]=j%2;
        offset[j]=logit;
    }
    double p[4]={};
    int counts[7]={};
    p12_exact_batch(1,&origin,&direction,10,pos.data(),y.data(),serve.data(),streak.data(),
                    breaks.data(),errors.data(),m.data(),arcs.data(),server.data(),breakers.data(),
                    offset.data(),base.data(),theta.data(),0.,1,-1,false,12,4,20,3,p,counts);
    const int paths=1<<stop;
    assert(counts[0]+counts[1]+counts[2]==paths);
    assert(counts[6]==paths);
    assert(std::abs(p[3]-1)<1e-13);
    std::array<int,3> expected{};
    double reference[3]={};
    for (int k=0;k<paths;++k) {
        int trail=0;
        bool event=false;
        for (int end=0;end<stop;++end) {
            int wins=0;
            for (int q=end+1;q<12;++q) ++wins;
            for (int q=0;q<=end;++q) wins+=(k>>q)&1;
            const bool opposite=(10*(wins-6)<=-12);
            trail=opposite ? trail+1 : 0;
            if (trail>=3) event=true;
        }
        int klass=event ? 0 : 1;
        ++expected[klass];
        const bool all_wins=k==paths-1;
        reference[klass]+=std::isinf(logit) ? (logit>0 ? all_wins : k==0) : 1./paths;
    }
    for (int k=0;k<3;++k) {
        assert(counts[k]==expected[k]);
        assert(std::abs(p[k]-reference[k])<1e-13);
        assert((counts[k+3]>0)==(p[k]>0));
    }
}

int main() {
    check(9,0.);
    check(10,0.);
    check(9,std::numeric_limits<double>::infinity());
    check(10,-std::numeric_limits<double>::infinity());
    std::cout << "Four native synthetic exact-path cases passed\n";
}
