// Vacancy-assisted safe initialization for stalled priorities. A simple path to an
// empty cell yields a simultaneous translation along it. It cannot contain a swap.
vector<int> warm, locked_cell, bfs_parent, bfs_queue;
int last_delivery_count = 0, last_delivery_tick = 0, recovery_order = -1;
long long assist_ticks = 0, assisted_steps = 0;
bool translation(int leader, int first) {
    if (locked_cell[first]) return false;
    const int origin=robots[leader].pos;
    std::fill(bfs_parent.begin(),bfs_parent.end(),-1);
    bfs_parent[first]=origin; bfs_parent[origin]=origin;
    int head=0,tail=1;
    bfs_queue[0]=first;
    while (head<tail) {
        int c=bfs_queue[head++];
        int id=occ[c];
        if (id<0) {
            // Commit links backwards. All positions touched are disjoint from prior chains.
            locked_cell[c]=1;
            while (c!=origin) {
                int prev=bfs_parent[c];
                warm[occ[prev]]=c;
                locked_cell[prev]=1;
                c=prev;
            }
            return true;
        }
        const auto &other=robots[id];
        if (other.dwell_rem || (other.klass && t%2)
            || (other.order>=0 && other.pos==other.goal)) continue;
        for (int v:m.adj[c]) {
            if (v<0 || locked_cell[v] || bfs_parent[v]>=0) continue;
            bfs_parent[v]=c; bfs_queue[tail++]=v;
        }
    }
    return false;
}
void warm_paths() {
    std::fill(locked_cell.begin(),locked_cell.end(),0);
    for (int i=0;i<n;++i) warm[i]=robots[i].pos;
    if (last_delivery_count!=delivered) {
        last_delivery_count=delivered;
        last_delivery_tick=t;
    }
    if (recovery_order>=0 && orders[recovery_order].delivered>=0) recovery_order=-1;
    if (recovery_order<0 && t-last_delivery_tick>=35) {
        for (const auto &r:robots)
            if (r.order>=0 && (recovery_order<0 || r.order<recovery_order)) recovery_order=r.order;
    }
    auto help=[&](int id) {
        const auto &r=robots[id];
        if (r.order<0 || r.pos==r.goal || locked_cell[r.pos] || r.dwell_rem || (r.klass && t%2)) return;
        const int phase=mix(seed+id+t/5)%4;
        for (int j=0;j<4;++j) {
            int v=m.adj[r.pos][(phase+j)%4];
            if (v>=0 && m.distance(v,r.goal)<m.distance(r.pos,r.goal) && translation(id,v)) return;
        }
    };
    if (recovery_order>=0) {
        const int id=orders[recovery_order].robot;
        help(id);
        // A heavy blocker may move only on the next even tick. Protect the
        // leader's progress while it waits so a reverse vacancy chain cannot undo it.
        locked_cell[robots[id].pos]=1;
    }
    for (int id:priority)
        if (robots[id].wait>=3 || (robots[id].order>=0 && robots[id].priority_age>65)) help(id);
    const int assisted=std::count_if(priority.begin(),priority.end(),[&](int id){return warm[id]!=robots[id].pos;});
    assist_ticks+=assisted>0; assisted_steps+=assisted;
}
