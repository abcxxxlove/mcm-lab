// Compiled together with the verified r3 path.cc, which provides f22 and sigma.
#include <array>
#include <limits>

namespace p12 {
struct State {
    std::array<int,30> y{}, serve{};
    std::array<int,10> breaks{};
    std::array<int,2> opportunities{}, wins{}, match_n{}, match_w{};
    std::array<double,40> errors{};
    double mean_sum=0., break_sum=0., short_sum=0., old_sum=0., m=0.;
    int observed=0, position=0, streak=0, opposite=0;
    bool event=false, unknown=false;
};

struct Tree {
    int horizon, window, min_role, tau, run_length, target, length, family, events;
    const int *arcs, *servers, *breakers;
    const double *offset, *base, *theta;
    double phi;
    double mass[4]{};
    int count[3]{}, supported_count[3]{}, terminal_count=0;

    void visit(const State& before, int depth, double weight, bool possible=true) {
        if (depth==horizon || before.position<0) {
            int label=before.event ? 0 : before.unknown ? 2 : 1;
            mass[label]+=weight;
            mass[3]+=(before.position<0)*weight;
            ++count[label];
            supported_count[label]+=possible;
            terminal_count+=(before.position<0);
            return;
        }
        const int pos=before.position, server=servers[pos], n=before.observed;
        double eta=offset[pos]+before.m;
        if (family==4) {
            const double k=theta[5];
            const double num=k*sigma(base[pos])+before.match_w[server];
            const double den=k*sigma(-base[pos])+before.match_n[server]-before.match_w[server];
            eta=std::log(num)-std::log(den)+offset[pos]-base[pos];
        }
        for (int y : {0,1}) {
            State s=before;
            int j=n%window;
            if (n>=window) {
                --s.opportunities[s.serve[j]];
                s.wins[s.serve[j]]-=s.y[j];
            }
            s.y[j]=y;
            s.serve[j]=server;
            ++s.opportunities[server];
            s.wins[server]+=y;
            int sign=f22(window,min_role,tau,s.opportunities[0],s.opportunities[1],s.wins[0],s.wins[1]);
            s.opposite=sign==target ? s.opposite+1 : 0;
            s.event=s.event || s.opposite>=run_length;
            s.unknown=s.unknown || sign==-2;
            if (family==4) {
                ++s.match_n[server];s.match_w[server]+=y;
            } else if (family==3) {
                const double e=y-sigma(base[pos]);
                if (n>=40) s.old_sum-=s.errors[n%40];
                if (n>=10) {
                    const double leaving=s.errors[(n-10)%40];
                    s.short_sum-=leaving;
                    s.old_sum+=leaving;
                }
                s.errors[n%40]=e;
                s.short_sum+=e;
                s.m=theta[5]*s.short_sum/std::min(n+1,10)+(n+1>=40 ? theta[6]*s.old_sum/30. : 0.);
            } else if (family>=0) {
                int direction=2*y-1;
                s.streak=s.streak*direction>0 ? std::clamp(s.streak+direction,-5,5) : direction;
                if (n>=10) s.break_sum-=s.breaks[n%10];
                s.breaks[n%10]=breakers[pos]==direction ? direction : 0;
                s.break_sum+=s.breaks[n%10];
                if (n>=length) s.mean_sum-=s.errors[n%length];
                s.errors[n%length]=y-sigma(family==2 ? base[pos] : offset[pos]);
                s.mean_sum+=s.errors[n%length];
                s.m=phi*s.m+theta[5]*s.mean_sum/std::min(n+1,length);
                if (events) s.m+=theta[6]*s.streak+theta[7]*s.break_sum/std::min(n+1,10);
            }
            s.position=arcs[2*pos+1-y];
            ++s.observed;
            const double branch_logit=y ? eta : -eta;
            visit(s,depth+1,weight*sigma(branch_logit),
                  possible && branch_logit!=-std::numeric_limits<double>::infinity());
        }
    }
};
}

extern "C" void p12_exact_batch(
    int rows, const int* origins, const int* directions, int h,
    const int* pos, const int* y, const int* serve, const int* streak, const int* breaks,
    const double* errors, const double* m, const int* arcs, const int* servers, const int* breakers,
    const double* offset, const double* base, const double* theta,
    double phi, int length, int family, int events, int w, int minimum, int tau, int run,
    double* probabilities, int* leaves
) {
    for (int i=0;i<rows;++i) {
        int t=origins[i];
        p12::State s{};
        s.observed=t; s.position=pos[t]; s.streak=streak[t-1]; s.m=m[t];
        for (int j=std::max(0,t-w);j<t;++j) {
            int k=j%w;
            s.y[k]=y[j]; s.serve[k]=serve[j];
            ++s.opportunities[serve[j]]; s.wins[serve[j]]+=y[j];
        }
        if (family==4) {
            for (int j=0;j<t;++j) {
                ++s.match_n[serve[j]];s.match_w[serve[j]]+=y[j];
            }
        } else if (family==3) {
            for (int j=std::max(0,t-40);j<t;++j) {
                s.errors[j%40]=errors[j];
                if (j>=t-10) s.short_sum+=errors[j];
                else s.old_sum+=errors[j];
            }
        } else if (family>=0) {
            for (int j=std::max(0,t-length);j<t;++j) {
                s.errors[j%length]=errors[j]; s.mean_sum+=errors[j];
            }
            for (int j=std::max(0,t-10);j<t;++j) {
                s.breaks[j%10]=breaks[j]; s.break_sum+=breaks[j];
            }
        }
        p12::Tree tree{h,w,minimum,tau,run,-directions[i],length,family,events,
                       arcs,servers,breakers,offset,base,theta,phi};
        tree.visit(s,0,1.);
        std::copy_n(tree.mass,4,probabilities+4*i);
        std::copy_n(tree.count,3,leaves+7*i);
        std::copy_n(tree.supported_count,3,leaves+7*i+3);
        leaves[7*i+6]=tree.terminal_count;
    }
}
