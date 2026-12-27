// Members of Sim. Order counters follow service completion, never mere arrival at a goal.
vector<int> pick_wip, bank_pre, bank_loaded, phys_pipe, station_dwell_override;
vector<float> dual;
int global_active = 0, gate = 0, pick_limit = 32, bank_limit = 32;
float alpha = 1, eta = .35f, routing_gain = 1;
int service(int cell) const {
    const int override_value = station_dwell_override[m.node[cell]];
    return override_value < 0 ? drop_dwell : override_value;
}
void sense_resource_pipeline() {
    std::fill(phys_pipe.begin(), phys_pipe.end(), 0);
    for (const auto &r : robots) {
        const int here = m.node[r.pos];
        ++phys_pipe[here];
        if (r.order < 0) continue;
        const auto &o = orders[r.order];
        const int destination = o.picked < 0 ? o.zone : m.node[o.drop];
        if (here != destination) ++phys_pipe[destination];
    }
}
void update_dual() {
    if (t % 10) return;
    for (int v = 0; v < nodes; ++v) {
        const float *obs = &node_obs[v * NF];
        const float load = obs[0] + .55f*obs[1] + .15f*obs[2] + .25f*obs[21];
        dual[v] = std::clamp(dual[v] + eta * (load - .75f), 0.f, 6.f);
    }
    // Demand gate uses only currently arrived orders. Suppresses price noise at light load.
    float pressure = 0;
    for (int z = 0; z < m.zones; ++z)
        pressure = std::max(pressure, (wip[z]+float(pending[z].size()))/m.capacity[z]);
    for (int v = 0; v < nodes; ++v)
        price[v] = routing_gain * dual[v] * std::clamp((pressure-2.f)/.5f, 0.f, 1.f);
}
float route_shadow(const Order &o) const {
    int c = o.pick, previous = -1;
    float sum = 0;
    int count = 0;
    while (true) {
        const int v = m.node[c];
        if (v != previous) { sum += dual[v]; ++count; previous = v; }
        if (c == o.drop) break;
        c = m.adj[c][m.direction(c, o.drop)];
    }
    return sum / count;
}
void admit_multi() {
    if (gate >= 3) update_dual();
    vector<int> queue;
    for (const auto &q : pending) queue.insert(queue.end(), q.begin(), q.end());
    if (queue.empty()) return;
    // Preserve exact FlowTA input order when every arrival clears the gate;
    // FIFO across zones resolves contention for shared banks.
    const bool backlog = std::any_of(queue.begin(),queue.end(),[&](int k){return orders[k].arrival<t;});
    if (backlog) std::sort(queue.begin(), queue.end());
    vector<int> pipe(phys_pipe);
    // The physical state contains robots only. Admission adds prospective reservations for unassigned orders.
    if (gate==2) for (int id : active) ++pipe[orders[id].zone];
    for (int k : queue) {
        const auto &o = orders[k];
        const int z=o.zone, w=m.node[o.drop], age=t-o.arrival;
        const float bank = bank_loaded[w] + alpha*bank_pre[w];
        bool admit_order = false;
        if (gate == 1) admit_order = pick_wip[z] < pick_limit && bank < bank_limit;
        if (gate == 2) {
            // Reserve the destination prospectively for pre-pick work as well.
            const float projected = pipe[w] + alpha*bank_pre[w];
            admit_order = pipe[z] < pick_limit && projected < bank_limit;
        }
        if (gate == 3) {
            const float urgency = 1.f + age/70.f;
            admit_order = age >= 260 || urgency >= route_shadow(o);
        }
        if (gate == 4) {
            const float relief = age >= 260 ? 1.f : 0.f;
            const float cp = pick_limit/(1.f+.15f*dual[z]*(1-relief));
            const float cb = bank_limit/(1.f+.15f*dual[w]*(1-relief));
            admit_order = pick_wip[z] < cp && bank < cb;
        }
        if (admit_order) { release(k); ++pipe[z]; }
    }
    for (auto &q : pending)
        q.erase(std::remove_if(q.begin(), q.end(), [&](int k){return orders[k].release >= 0;}), q.end());
}
