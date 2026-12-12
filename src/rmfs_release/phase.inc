// Modes 1..5 use identical contention ranking and FlowTA. Modes 6..8 retain
// the Round 1 cross-zone queue order for literal one-factor comparisons.
enum ResourceMode { ORIGINAL=1, PICK_ONLY, BANK_ONLY, RANK_PHASE, RANK_DWELL,
                    FIFO_DWELL, GEO_BANK, GEO_ARTERIAL, LEARNED, FIFO_PICK, FIFO_BANK };
int elastic=0; // 1 raw loaded (ZoneCap), 2 same-side utilization, 3 all banks
int mp_mode=0, total_limit=1000000000;
vector<int> pick_caps, bank_caps, drop_start;
vector<float> dwell_ewma, dwell_seen;
vector<int> active_bank_ids;
long long bypass=0;
std::array<long long,12> telemetry{};
int bank0_node=-1, steady_start=200, steady_end=0, release_period=1;
bool fault_enabled=false;
int fault_start=200, fault_end=700, fault_dwell=16;
vector<vector<int>> nearest;
// Use a walkable grid cell nearest to the geometric centroid. Resolve ties by cell ID.
int centroid(int bank) const {
    const auto &sites=m.bank[bank];
    int sx=0, sy=0, k=int(sites.size());
    for (int c:sites) { sx+=m.linear[c]%m.width; sy+=m.linear[c]/m.width; }
    std::pair<long long,int> best{std::numeric_limits<long long>::max(),-1};
    for (int c=0;c<m.count;++c) {
        long long dx=k*(m.linear[c]%m.width)-sx, dy=k*(m.linear[c]/m.width)-sy;
        best=std::min(best,std::make_pair(dx*dx+dy*dy,c));
    }
    return best.second;
}
void prepare_nearest() {
    nearest.resize(m.bank.size());
    for (int bank:active_bank_ids) {
        vector<std::pair<int,int>> candidates;
        int center=centroid(bank);
        for (int alt:active_bank_ids) if (alt!=bank)
            candidates.emplace_back(m.distance(center,centroid(alt)),alt);
        std::sort(candidates.begin(),candidates.end());
        for (size_t j=0;j<std::min<size_t>(2,candidates.size());++j)
            nearest[bank].push_back(candidates[j].second);
    }
}
void init_mp() {
    for (int i=0; i<int(m.bank.size()); ++i)
        if (!m.bank[i].empty()) active_bank_ids.push_back(i);
    if (!active_bank_ids.empty()) bank0_node=m.node[m.bank[active_bank_ids.front()].front()];
    pick_caps.assign(nodes,1000000000); bank_caps=pick_caps;
    drop_start.assign(n,-1); dwell_ewma.assign(nodes,4.f); dwell_seen=dwell_ewma;
}
void observe_drop(int i,const Order &o) {
    const int w=m.node[o.drop];
    require(drop_start[i]>=0,"delivery without observed service start");
    const int duration=t+1-drop_start[i];
    dwell_ewma[w]=.75f*dwell_ewma[w]+.25f*duration;
    drop_start[i]=-1;
}
void observe_anchors() {
    dwell_seen=dwell_ewma;
    for (int i=0;i<n;++i) {
        const auto &r=robots[i];
        if (drop_start[i]<0 || r.order<0 || r.dwell_rem<=0) continue;
        const int w=m.node[orders[r.order].drop];
        dwell_seen[w]=std::max(dwell_seen[w],float(t-drop_start[i]+r.dwell_rem));
    }
}
bool shortage(int z) const {
    const float *f=&node_obs[z*NF];
    if (!(f[17]>0 && f[18]==0)) return false;
    for (const auto &r:robots) {
        if (!r.klass || r.order<0 || orders[r.order].picked<0) continue;
        const int left=r.dwell_rem?r.dwell_rem:2*m.distance(r.pos,r.goal)+forecast_dwell(r.goal);
        if (left<=10 && std::any_of(m.pick[z].begin(),m.pick[z].end(),
              [&](int p){return left+2*m.distance(r.goal,p)<=25;})) return false;
    }
    return true;
}
// Pending orders retain the original station; the chosen drop is committed once in release().
int alternative(int k,const vector<int> &cap) const {
    const auto &o=orders[k];
    if(!elastic) return o.drop;
    const int w=m.node[o.drop];
    const int banks_per_side = int(m.bank.size()) / 2;
    int primary = -1;
    for (int i : active_bank_ids)
        if (m.node[m.bank[i].front()] == w) primary = i;
    require(primary >= 0, "unknown primary bank");
    int backup = primary;
    for (int i : active_bank_ids) {
        if (i == primary || i / banks_per_side != primary / banks_per_side) continue;
        if (i > primary) { backup = i; break; }
        backup = i;
    }
    auto load=[&](int v){return bank_loaded[v]+alpha*bank_pre[v];};
    int best=primary;
    for(int i : (elastic==4 ? nearest[primary] : active_bank_ids)) {
        if(i==primary || (elastic!=3 && elastic!=4 && i!=backup)) continue;
        int v=m.node[m.bank[i][0]],current=m.node[m.bank[best][0]];
        if(elastic==5) {
            if(bank_loaded[v]+bank_pre[v]<bank_loaded[current]+bank_pre[current]) best=i;
            continue;
        }
        if(elastic==1) {if(bank_loaded[v]<bank_loaded[current]) best=i;continue;}
        if(load(v)<cap[v] && (load(current)>=cap[current] ||
              load(v)/cap[v]<load(current)/cap[current]-1e-6f)) best=i;
    }
    return best==primary ? o.drop : m.bank[best][o.id%m.bank[best].size()];
}
void admit_phase() {
    vector<int> queue;
    for (const auto &q:pending) queue.insert(queue.end(),q.begin(),q.end());
    if (queue.empty()) return;
    const bool ranked=mp_mode<=RANK_DWELL || mp_mode==LEARNED;
    const bool dwell=mp_mode==RANK_DWELL || mp_mode==FIFO_DWELL || mp_mode==LEARNED;
    vector<int> cap(bank_caps);
    if (dwell) {
        observe_anchors();
        for (int w=0;w<nodes;++w)
            cap[w]=std::max(4,int(std::lround(bank_caps[w]*std::min(1.f,4.f/std::max(4.f,dwell_seen[w])))));
    }
    const auto &pick=mp_mode==ORIGINAL?wip:pick_wip;
    auto bank_full=[&](int w){return bank_loaded[w]+alpha*bank_pre[w]>=cap[w];};
    auto eligible=[&](int k){
        const auto &o=orders[k];
        return global_active<total_limit && pick[o.zone]<pick_caps[o.zone] && !bank_full(m.node[alternative(k,cap)]);
    };
    // When all arrivals can clear together keep the original per-zone queue order,
    // including identical dispatch ties. Only contenders need expensive route scores.
    vector<int> dz(m.zones),db(nodes);
    bool contention=global_active+int(queue.size())>total_limit;
    for (int k:queue) {
        const auto &o=orders[k]; const int w=m.node[o.drop];
        if (pick[o.zone]+(++dz[o.zone])>pick_caps[o.zone]) contention=true;
        if (bank_loaded[w]+alpha*(bank_pre[w]+db[w]++)>=cap[w]) contention=true;
    }
    if (!ranked && std::any_of(queue.begin(),queue.end(),[&](int k){return orders[k].arrival<t;}))
        std::sort(queue.begin(),queue.end());
    if (ranked && contention) {
        vector<std::tuple<int,double,int>> priority;
        vector<int> heavy(m.zones,-1);
        for (int k:queue) {
            if (!eligible(k)) continue;
            const auto &o=orders[k]; const int age=t-o.arrival;
            if (o.klass && heavy[o.zone]<0) heavy[o.zone]=shortage(o.zone);
            const double score=age>=260?double(o.arrival):route_cost(o.pick,o.drop)-.55f*age+
                               (o.klass && heavy[o.zone]>0?24.f:0.f);
            priority.emplace_back(age>=260?0:1,score,k);
        }
        std::sort(priority.begin(),priority.end());
        queue.clear();
        for (auto entry:priority) queue.push_back(std::get<2>(entry));
    }
    // A full bank rejects only that destination. Count same-zone admissions
    // when a pending older/equal-id order for another full bank was bypassed.
    vector<int> blocked(m.zones,1000000000);
    for (int z=0;z<m.zones;++z)
        for (int k:pending[z]) if (bank_full(m.node[orders[k].drop])) {blocked[z]=k;break;}
    for (int k:queue) {
        const auto &o=orders[k];
        if (eligible(k)) {
            if (blocked[o.zone]<k) ++bypass;
            release(k, elastic ? alternative(k,cap) : o.drop);
        }
        else if (bank_full(m.node[o.drop])) blocked[o.zone]=std::min(blocked[o.zone],k);
    }
    for (auto &q:pending)
        q.erase(std::remove_if(q.begin(),q.end(),[&](int k){return orders[k].release>=0;}),q.end());
}
