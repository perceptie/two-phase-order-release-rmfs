#include "vacancy.inc"
static constexpr int RH_WINDOW = 5;
vector<int> rh_vertex, rh_from, rh_stamp, rh_first;
vector<float> rh_cost;
int rh_gen = 0;
long long rh_wall_ns = 0, rh_cpu_ns = 0;
long long rh_plans = 0, rh_expanded = 0, rh_fallback = 0;
void rhcr_plan() {
    const int cells = m.count, levels = RH_WINDOW+1;
    if (rh_vertex.empty()) {
        rh_vertex.resize(levels*cells); rh_from.resize(levels*cells);
        rh_stamp.resize(levels*cells); rh_cost.resize(levels*cells);
        rh_first.resize(levels*cells); warm.resize(n); locked_cell.resize(cells);
        bfs_queue.resize(cells); bfs_parent.resize(cells);
    }
    std::sort(priority.begin(), priority.end(), [&](int a, int b){
        auto key = [&](int id) {
            const auto &r=robots[id];
            return std::make_tuple(r.dwell_rem>0, r.order>=0 && orders[r.order].picked>=0,
                                   r.order>=0, r.priority_age, r.wait, mix(seed+id+17*(t/8)));
        };
        return key(a)>key(b);
    });
    warm_paths();
    std::fill(rh_vertex.begin(),rh_vertex.end(),-1);
    for (int id=0;id<n;++id) {
        for (int s=1;s<=RH_WINDOW;++s) {
            rh_vertex[s*cells+warm[id]]=id;
            rh_from[s*cells+warm[id]]=s==1 ? robots[id].pos : warm[id];
        }
    }
    struct Entry { float f; int s; uint32_t tie; int cell; };
    auto later=[](const Entry &a,const Entry &b) {
        if (a.f!=b.f) return a.f>b.f;
        if (a.s!=b.s) return a.s<b.s;
        return a.tie>b.tie;
    };
    const uint32_t salt=mix(seed ^ uint32_t(t/8));
    for (int id : priority) {
        auto &r=robots[id];
        next[id]=warm[id];
        int goal=r.goal;
        const bool protect_first = recovery_order>=0 && r.order==recovery_order;
        if (r.dwell_rem>0 || (r.pos==goal && warm[id]==r.pos)) continue;
        ++rh_plans; ++rh_gen;
        std::priority_queue<Entry,vector<Entry>,decltype(later)> open(later);
        rh_cost[r.pos]=0;
        rh_stamp[r.pos]=rh_gen;
        open.push({float(m.distance(r.pos,goal)),0,0,r.pos});
        int terminal=-1;
        while (!open.empty()) {
            const Entry e=open.top(); open.pop();
            const int index=e.s*cells+e.cell;
            if (e.f>rh_cost[index]+m.distance(e.cell,goal)+1e-5f) continue;
            if (e.s==RH_WINDOW) { terminal=e.cell; break; }
            ++rh_expanded;
            const int base=(e.s+1)*cells;
            const bool pinned = (r.klass && (t+e.s)%2) || (e.cell==goal && (e.s>0 || warm[id]==r.pos));
            for (int d=pinned?4:0; d<=4; ++d) {
                const int v=d==4 ? e.cell : m.adj[e.cell][d];
                if (v<0 || (e.s==0 && (warm[id]!=r.pos || protect_first) && v!=warm[id])) continue;
                const int occupant=rh_vertex[base+v];
                if (occupant>=0 && occupant!=id) continue;
                const int reverse=rh_vertex[base+e.cell];
                if (v!=e.cell && reverse>=0 && reverse!=id && rh_from[base+e.cell]==v) continue;
                const int key=base+v;
                const float g=rh_cost[index]+1.f+price[m.node[v]];
                if (rh_stamp[key]==rh_gen && g>=rh_cost[key]) continue;
                rh_stamp[key]=rh_gen; rh_cost[key]=g; rh_first[key]=e.cell;
                open.push({g+m.distance(v,goal),e.s+1,mix(salt^mix(id+3)^mix(key)),v});
            }
        }
        if (terminal<0) { ++rh_fallback; continue; }
        for (int s=1;s<=RH_WINDOW;++s) rh_vertex[s*cells+warm[id]]=-1;
        for (int s=RH_WINDOW;s>0;--s) {
            const int key=s*cells+terminal;
            rh_vertex[key]=id;
            rh_from[key]=rh_first[key];
            if (s==1) next[id]=terminal;
            terminal=rh_first[key];
        }
    }
}
