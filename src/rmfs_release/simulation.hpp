#pragma once
#include "assignment.hpp"
#include <chrono>
#include <ctime>
#ifdef RMFS_REPLAY_SHUFFLE
#include "replay_shuffle.hpp"
#endif

namespace wh {
constexpr int LEGACY_NF = 21, NF = 23, EF = 4;
enum Method { GREEDY, FLOW, CONWIP, ZONECAP, DAD, PRESSURE, EXTERNAL };
struct Order {
    int id, pick, drop, arrival, klass, zone;
    int release = -1, assign = -1, picked = -1, delivered = -1, robot = -1;
};
struct Robot {
    int pos, home, klass, order = -1, goal = -1, wait = 0, priority_age = 0;
    int guide_goal = -1, cursor = 0, guide_tick = -999;
    int dwell_rem = 0;
    vector<int> guide;
};
inline uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}
struct Sim {
    std::shared_ptr<const Map> geometry_ptr;
    const Map &m;
    int n, planner, seed, t = 0, arrived = 0, delivered = 0, nodes;
    int pick_dwell, drop_dwell;
    long long attempts = 0, stalls = 0;
    vector<Order> orders;
    vector<Robot> robots;
    vector<vector<int>> pending;
    vector<int> active, wip, occ, reserved, next, priority, actions;
    vector<float> occupancy, traffic, opposing, price, node_obs, edge_obs, short_arr, long_arr;
    vector<float> eflow, edemand;
    static constexpr int WINDOW = 8;
    vector<std::array<int, WINDOW>> ndead, ntries, nconf;
    vector<int> last_active, last_stall;
    vector<float> path_dist;
    vector<int> parent, stamp;
    int astar_generation = 0;
    #include "resources.inc"
    #include "phase.inc"
    #include "rhcr.inc"
    Sim(int layout, int fleet, int guide, int init_seed, bool hetero, const int *raw, int count,
        int pick_service = 0, int drop_service = 0)
        : geometry_ptr(geometry(layout)), m(*geometry_ptr), n(fleet), planner(guide), seed(init_seed),
          nodes(m.type.size()), pick_dwell(pick_service), drop_dwell(drop_service) {
        require(pick_dwell >= 0 && drop_dwell >= 0, "negative service dwell");
        require(n > 0, "empty fleet");
        require(planner >= 0 && planner <= 2, "unknown planner");
        auto homes = m.parking;
        std::mt19937 rng(seed);
#ifdef RMFS_REPLAY_SHUFFLE
        evaluation_shuffle(homes, rng);
#else
        std::shuffle(homes.begin(), homes.end(), rng);
#endif
        if (n > int(homes.size()) && layout == 5 && n <= 240) {
            // Preserve all nominal homes. Only overflow robots use the inner apron.
            vector<int> overflow;
            for (int c=0; c<m.count; ++c) {
                int y=m.linear[c]/m.width;
                if ((y==2 || y==m.height-3) && m.type[m.node[c]]==2 &&
                    std::find(homes.begin(), homes.end(), c)==homes.end() &&
                    std::find(m.stations.begin(), m.stations.end(), c)==m.stations.end())
                    overflow.push_back(c);
            }
#ifdef RMFS_REPLAY_SHUFFLE
            evaluation_shuffle(overflow, rng);
#else
            std::shuffle(overflow.begin(), overflow.end(), rng);
#endif
            homes.insert(homes.end(), overflow.begin(), overflow.end());
        }
        require(n <= int(homes.size()), "fleet exceeds staging capacity");
        for (int i = 0; i < n; i++) {
            Robot r{};
            r.pos = r.home = r.goal = homes[i];
            r.klass = hetero && i % 3 == 0;
            robots.push_back(r);
        }
        for (int i = 0; i < count; i++) {
            const int *a = raw + 6 * i;
            Order o{a[0], a[1], a[2], a[3], a[4], a[5]};
            require(o.id == i && o.pick >= 0 && o.pick < m.count && o.zone >= 0 && o.zone < m.zones &&
                        m.node[o.pick] == o.zone,
                    "invalid pickup or id");
            require(std::find(m.stations.begin(), m.stations.end(), o.drop) != m.stations.end(),
                    "invalid station");
            require(o.arrival >= 0 && (!i || o.arrival >= orders.back().arrival), "unordered arrivals");
            require(o.klass == 0 || (o.klass == 1 && hetero), "unsupported order class");
            orders.push_back(o);
        }
        pick_wip.resize(nodes); bank_pre.resize(nodes); bank_loaded.resize(nodes);
        phys_pipe.resize(nodes); dual.resize(nodes); station_dwell_override.assign(nodes,-1);
        init_mp();
        pending.resize(m.zones);
        wip.resize(m.zones);
        occ.assign(m.count, -1);
        reserved = occ;
        next.resize(n);
        priority.resize(n);
        actions.resize(n);
        std::iota(priority.begin(), priority.end(), 0);
        occupancy.resize(m.count);
        traffic.resize(4 * m.count);
        opposing.resize(4 * m.count);
        price.resize(nodes);
        node_obs.resize(nodes * NF);
        edge_obs.resize(m.edges.size() * EF);
        eflow.resize(m.edges.size());
        edemand = eflow;
        short_arr.resize(nodes);
        long_arr.resize(nodes);
        ndead.resize(nodes);
        ntries.resize(nodes);
        nconf.resize(nodes);
        last_active.resize(nodes);
        last_stall.resize(nodes);
        path_dist.resize(m.count);
        parent.resize(m.count);
        stamp.resize(m.count);
        for (int i = 0; i < n; i++)
            occ[robots[i].pos] = i;
        ingest();
        sense_resource_pipeline();
        observe();
    }
    void ingest() {
        vector<int> counts(m.zones);
        while (arrived < int(orders.size()) && orders[arrived].arrival == t) {
            auto &o = orders[arrived++];
            pending[o.zone].push_back(o.id);
            counts[o.zone]++;
        }
        for (int z = 0; z < m.zones; z++) {
            short_arr[z] = 0.8f * short_arr[z] + 0.2f * counts[z];
            long_arr[z] = 0.97f * long_arr[z] + 0.03f * counts[z];
        }
    }
    float link_cost(int c, int d) const {
        int v = m.adj[c][d];
        return 1.0f + 1.7f * occupancy[v] + 3.5f * traffic[4 * v + (d + 2) % 4] +
               1.5f * opposing[4 * c + d] + price[m.node[v]];
    }
    float route_cost(int from, int goal) const {
        float sum = 0;
        while (from != goal) {
            int d = m.direction(from, goal);
            sum += link_cost(from, d);
            from = m.adj[from][d];
        }
        return sum;
    }
    void refresh_guide(int id) {
        auto &r = robots[id];
        if (!planner || r.order < 0) {
            r.guide.clear();
            r.guide_goal = -1;
            return;
        }
        if (r.guide_goal == r.goal && t - r.guide_tick < 24 &&
            !(t - r.guide_tick >= 8 &&
              m.distance(r.pos, r.guide[std::min(r.cursor + 1, int(r.guide.size()) - 1)]) > 3))
            return;
        int start = r.pos, goal = r.goal;
        ++astar_generation;
        using Entry = std::pair<float, int>;
        std::priority_queue<Entry, vector<Entry>, std::greater<Entry>> open;
        stamp[start] = astar_generation;
        path_dist[start] = 0;
        parent[start] = -1;
        open.emplace(float(m.distance(start, goal)), start);
        while (!open.empty()) {
            auto [f, c] = open.top();
            open.pop();
            if (f > path_dist[c] + m.distance(c, goal) + 0.0001f)
                continue;
            if (c == goal)
                break;
            for (int d = 0; d < 4; d++) {
                int v = m.adj[c][d];
                if (v < 0)
                    continue;
                float alt = path_dist[c] + link_cost(c, d);
                if (stamp[v] == astar_generation && alt >= path_dist[v])
                    continue;
                stamp[v] = astar_generation;
                path_dist[v] = alt;
                parent[v] = c;
                open.emplace(alt + m.distance(v, goal), v);
            }
        }
        r.guide.clear();
        for (int c = goal; c >= 0; c = parent[c])
            r.guide.push_back(c);
        std::reverse(r.guide.begin(), r.guide.end());
        r.cursor = 0;
        r.guide_goal = goal;
        r.guide_tick = t;
    }
    int waypoint(const Robot &r) const {
        if (r.guide_goal != r.goal || r.guide.empty())
            return r.goal;
        return r.guide[std::min(r.cursor + 1, int(r.guide.size()) - 1)];
    }
    void admit_targets(const int *targets, int guard, float age_weight, float class_penalty,
                       bool use_freeing = true) {
        for (int z = 0; z < m.zones; ++z) {
            auto &q = pending[z];
            const int slots = std::min(int(q.size()), std::max(0, targets[z] - wip[z]));
            if (!slots) continue;
            // The stable pending list is exactly ZoneCap's queue and tie order.
            if (guard == 0 || slots == int(q.size())) {
                for (int j = 0; j < slots; ++j) release(q[j]);
                q.erase(q.begin(), q.begin() + slots);
                continue;
            }
            const float *f = &node_obs[z * NF];
            bool heavy_shortage = f[17] > 0 && f[18] == 0;
            if (heavy_shortage && use_freeing) {
                for (const auto &r : robots) {
                    if (!r.klass || r.order < 0 || orders[r.order].picked < 0) continue;
                    const int eta = r.dwell_rem ? r.dwell_rem : 2*m.distance(r.pos,r.goal)+service(r.goal);
                    if (eta > 10) continue;
                    // A station and a picking aisle can be close across an arterial macro.
                    const bool reachable = std::any_of(m.pick[z].begin(), m.pick[z].end(),
                        [&](int p) { return eta + 2*m.distance(r.goal,p) <= 25; });
                    if (reachable) { heavy_shortage = false; break; }
                }
            }
            // Expiry starts FIFO priority within physically available cap slots.
            vector<std::tuple<int, double, int>> ranked;
            ranked.reserve(q.size());
            for (int k : q) {
                const auto &o = orders[k];
                const int age = t - o.arrival;
                const bool expired = age >= guard;
                const double score = expired ? double(o.arrival) : route_cost(o.pick, o.drop)
                    - age_weight * age + (o.klass && heavy_shortage ? class_penalty : 0.f);
                ranked.emplace_back(expired ? 0 : 1, score, k);
            }
            std::partial_sort(ranked.begin(), ranked.begin()+slots, ranked.end());
            for (int j = 0; j < slots; ++j) release(std::get<2>(ranked[j]));
            q.erase(std::remove_if(q.begin(), q.end(), [&](int k) { return orders[k].release >= 0; }), q.end());
        }
    }
    void admit(int method, double param, const int *quotas) {
        int total = std::accumulate(wip.begin(), wip.end(), 0);
        // Global cap uses global FIFO, independent of storage-zone numbering.
        if (method == CONWIP) {
            vector<int> available;
            for (auto &q : pending)
                available.insert(available.end(), q.begin(), q.end());
            int budget =
                std::min(int(available.size()), std::max(0, int(std::lround(n * param)) - total));
            if (budget > 0) {
                std::partial_sort(available.begin(), available.begin() + budget, available.end());
                for (int j = 0; j < budget; j++)
                    release(available[j]);
                for (auto &q : pending)
                    q.erase(std::remove_if(q.begin(), q.end(),
                                           [&](int k) { return orders[k].release >= 0; }),
                            q.end());
            }
            return;
        }
        for (int z = 0; z < m.zones; z++) {
            auto &q = pending[z];
            int admitted = 0;
            size_t waiting = 0;
            if (method == EXTERNAL) {
                const int budget = std::min(int(q.size()), quotas[z]);
                if (budget <= 0)
                    continue;
                if (budget == int(q.size())) {
                    for (int id : q)
                        release(id);
                    q.clear();
                    continue;
                }
                // Oldest arrivals first; orders of equal age prefer cheaper corridor traffic.
                vector<std::tuple<int, float, int>> ranked;
                for (int id : q) {
                    auto &o = orders[id];
                    ranked.emplace_back(o.arrival, route_cost(o.pick, o.drop), id);
                }
                std::partial_sort(ranked.begin(), ranked.begin() + budget, ranked.end());
                for (int j = 0; j < budget; j++)
                    release(std::get<2>(ranked[j]));
                q.erase(
                    std::remove_if(q.begin(), q.end(), [&](int k) { return orders[k].release >= 0; }),
                    q.end());
                continue;
            }
            const float *f = &node_obs[z * NF];
            for (int id : q) {
                auto &o = orders[id];
                int age = t - o.arrival;
                bool ok = true;
                if (method == ZONECAP)
                    ok = wip[z] < std::max(1, int(std::lround(param)));
                if (method == DAD) {
                    float burden = wip[z] / float(m.capacity[z]) + f[0] + f[1] +
                                   m.distance(o.pick, o.drop) / float(m.width + m.height);
                    ok = burden <= param || age >= 80;
                }
                if (method == PRESSURE) {
                    float pressure = (float(q.size() - admitted) + 0.25f * age) / (1.0f + wip[z]);
                    ok = pressure >= param * (1 + 2 * f[0] + f[1] + f[2]);
                }
                if (ok) {
                    release(id);
                    admitted++;
                } else
                    q[waiting++] = id;
            }
            q.resize(waiting);
        }
    }
    void release(int id, int selected_drop=-1) {
        auto &o = orders[id];
        require(o.release<0,"order released twice");
        if (elastic) o.drop = selected_drop >= 0 ? selected_drop : alternative(id,bank_caps);
        o.release = t;
        ++pick_wip[o.zone]; ++bank_pre[m.node[o.drop]]; ++global_active;
        wip[o.zone]++;
        active.push_back(id);
    }
    void assign(int method) {
        if (active.empty())
            return;
        vector<int> idle;
        for (int i = 0; i < n; i++)
            if (robots[i].order < 0)
                idle.push_back(i);
        if (idle.empty())
            return;
        auto bind = [&](int i, int k) {
            auto &r = robots[i];
            auto &o = orders[k];
            r.order = k;
            r.goal = o.pick;
            r.dwell_rem = r.pos == o.pick ? pick_dwell : 0;
            r.priority_age = 0;
            o.assign = t;
            o.robot = i;
        };
        if (method == GREEDY) {
            vector<std::tuple<int, int, int>> pairs;
            for (int i : idle)
                for (int k : active)
                    if (robots[i].klass >= orders[k].klass)
                        pairs.emplace_back(m.distance(robots[i].pos, orders[k].pick), k, i);
            std::sort(pairs.begin(), pairs.end());
            for (auto [dist, k, i] : pairs)
                if (robots[i].order < 0 && orders[k].assign < 0)
                    bind(i, k);
        } else {
            int ni = idle.size(), na = active.size();
            bool transpose = ni > na;
            int nr = std::min(ni, na), nc = std::max(ni, na);
            vector<double> costs(nr * nc);
            double max_cost = 1;
            vector<float> legs(na);
            for (int j = 0; j < na; j++) {
                auto &o = orders[active[j]];
                legs[j] = route_cost(o.pick, o.drop);
            }
            for (int a = 0; a < ni; a++)
                for (int b = 0; b < na; b++) {
                    auto &r = robots[idle[a]];
                    auto &o = orders[active[b]];
                    double value =
                        (r.klass + 1) * (route_cost(r.pos, o.pick) + legs[b]) - 0.55 * (t - o.arrival);
                    max_cost = std::max(max_cost, std::abs(value));
                    costs[transpose ? b * nc + a : a * nc + b] =
                        r.klass < o.klass ? std::numeric_limits<double>::infinity() : value;
                }
            double forbidden = (2 * nr + 1) * max_cost + 1;
            for (auto &c : costs)
                if (!std::isfinite(c))
                    c = forbidden;
            auto assignment = hungarian(costs, nr, nc);
            for (int i = 0; i < nr; i++) {
                int j = assignment[i];
                if (costs[i * nc + j] == forbidden)
                    continue;
                bind(idle[transpose ? j : i], active[transpose ? i : j]);
            }
        }
        active.erase(
            std::remove_if(active.begin(), active.end(), [&](int k) { return orders[k].assign >= 0; }),
            active.end());
    }
    bool plan(int id, int caller) {
        const auto &r = robots[id];
        int c = r.pos, target = waypoint(r);
        std::array<std::pair<uint64_t, int>, 5> candidates;
        int k = 0;
        for (int d = 0; d <= 4; d++) {
            int v = d == 4 ? c : m.adj[c][d];
            if (v < 0 || reserved[v] != -1 || (caller >= 0 && v == robots[caller].pos))
                continue;
            uint32_t tie = mix(uint32_t(seed) ^ mix(t + 1) ^ mix(id + 7) ^ mix(v + 31));
            uint64_t score = (uint64_t(m.distance(v, target)) << 32) | tie;
            candidates[k++] = {score, v};
        }
        // At most five choices. Insertion sort avoids heap allocation in recursive calls.
        for (int a = 1; a < k; a++) {
            auto value = candidates[a];
            int b = a;
            while (b > 0 && value < candidates[b - 1]) {
                candidates[b] = candidates[b - 1];
                b--;
            }
            candidates[b] = value;
        }
        for (int i = 0; i < k; i++) {
            int v = candidates[i].second;
            if (reserved[v] != -1)
                continue;
            reserved[v] = id;
            next[id] = v;
            int other = occ[v];
            if (other >= 0 && next[other] < 0 && !plan(other, id))
                continue;
            return true;
        }
        reserved[c] = id;
        next[id] = c;
        return false;
    }
    void move() {
        int slot = t % WINDOW;
        for (int v = 0; v < nodes; v++)
            ndead[v][slot] = ntries[v][slot] = nconf[v][slot] = 0;
        std::fill(last_active.begin(), last_active.end(), 0);
        std::fill(last_stall.begin(), last_stall.end(), 0);
        std::fill(next.begin(), next.end(), -1);
        std::fill(reserved.begin(), reserved.end(), -1);
        for (int i = 0; i < n; i++) {
            auto &r = robots[i];
            if (planner != 2) refresh_guide(i);
            int g = waypoint(r);
            actions[i] = r.pos == g ? 4 : m.direction(r.pos, g);
            if (r.dwell_rem > 0 || (r.klass && t % 2 == 1)) {
                next[i] = r.pos;
                reserved[r.pos] = i;
            }
        }
        if (planner == 2) {
            const auto start = std::chrono::steady_clock::now();
            const auto cpu = std::clock();
            rhcr_plan();
            rh_wall_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
            rh_cpu_ns += static_cast<long long>((std::clock()-cpu)*(1.e9/CLOCKS_PER_SEC));
        }
        else {
        std::sort(priority.begin(), priority.end(), [&](int a, int b) {
            auto rank = [&](int i) {
                auto &r = robots[i];
                return std::make_tuple(r.priority_age, r.order >= 0 && orders[r.order].picked >= 0,
                                       r.order >= 0, r.wait, -i);
            };
            return rank(a) > rank(b);
        });
        for (int i : priority)
            if (next[i] < 0)
                plan(i, -1);
        }
        // Mandatory runtime checks independent of NDEBUG, performed before committing any move.
        std::fill(reserved.begin(), reserved.end(), -1);
        for (int i = 0; i < n; i++) {
            int c = robots[i].pos, v = next[i];
            require(v >= 0 && v < m.count, "wall collision");
            require(v == c || std::find(m.adj[c].begin(), m.adj[c].end(), v) != m.adj[c].end(),
                    "non-grid move");
            require(reserved[v] < 0, "vertex collision");
            reserved[v] = i;
            require(v == c || occ[v] < 0 || next[occ[v]] != c, "edge-swap collision");
            require(!(robots[i].klass && t % 2 == 1 && c != v), "heavy robot speed violation");
            if (robots[i].dwell_rem > 0)
                require(c == v && c == robots[i].goal && robots[i].order >= 0,
                        "anchored service robot moved or lost goal");
        }
        for (float &f : traffic)
            f *= 0.875f;
        for (float &f : occupancy)
            f *= 0.875f;
        for (float &f : opposing)
            f *= 0.875f;
        for (float &f : eflow)
            f *= 0.875f;
        for (float &f : edemand)
            f *= 0.875f;
        for (int i = 0; i < n; i++) {
            auto &r = robots[i];
            int c = r.pos, v = next[i], z = m.node[c], w = waypoint(r), d = actions[i];
            const bool serving = r.dwell_rem > 0;
            const int category = serving ? 2 : (v != c ? 0 : (r.order >= 0 ? 1 : 3));
            ++telemetry[category];
            bool steady = t >= steady_start && t < steady_end;
            if (steady) ++telemetry[6+category];
            if (serving && orders[r.order].picked >= 0) {
                ++telemetry[4];
                if (steady) ++telemetry[10];
                if (z == bank0_node) {
                    ++telemetry[5];
                    if (steady) ++telemetry[11];
                }
            }
            bool eligible = !(r.klass && t % 2 == 1);
            if (r.order >= 0)
                last_active[z]++;
            if (r.order >= 0 && eligible && r.pos != r.goal) {
                attempts++;
                ntries[z][slot]++;
                if (m.distance(v, w) >= m.distance(c, w)) {
                    stalls++;
                    ndead[z][slot]++;
                    last_stall[z]++;
                }
            }
            if (eligible && d != 4) {
                int dest = m.adj[c][d], other = occ[dest];
                if (other >= 0 && actions[other] == (d + 2) % 4 &&
                    !(robots[other].klass && t % 2 == 1)) {
                    nconf[z][slot]++;
                    opposing[4 * c + d] += 0.125f;
                    int e = m.edge_at[c][d];
                    if (e >= 0)
                        edemand[e] += 0.125f;
                }
            }
            if (v != c) {
                int dir = m.direction(c, v);
                traffic[4 * c + dir] += 0.125f;
                int e = m.edge_at[c][dir];
                if (e >= 0)
                    eflow[e] += 0.125f;
            }
            occupancy[v] += 0.125f;
            r.pos = v;
            r.wait = (c == v && v != r.goal) ? r.wait + 1 : 0;
            r.priority_age = (v != r.goal && r.order >= 0) ? r.priority_age + 1 : 0;
            if (!r.guide.empty() && r.cursor + 1 < int(r.guide.size()) && v == r.guide[r.cursor + 1])
                r.cursor++;
            if (r.order >= 0 && v == r.goal) {
                auto &o = orders[r.order];
                if (r.dwell_rem > 0) {
                    if (--r.dwell_rem > 0) continue;
                } else {
                    r.dwell_rem = o.picked < 0 ? pick_dwell : service(o.drop);
                    if (o.picked >= 0) drop_start[i] = t + 1;
                    if (r.dwell_rem > 0) continue;
                }
                r.guide.clear();
                r.guide_goal = -1;
                if (o.picked < 0) {
                    --pick_wip[o.zone]; --bank_pre[m.node[o.drop]]; ++bank_loaded[m.node[o.drop]];
                    o.picked = t + 1;
                    r.goal = o.drop;
                } else {
                    --bank_loaded[m.node[o.drop]]; --global_active;
                    observe_drop(i, o);
                    o.delivered = t + 1;
                    delivered++;
                    wip[o.zone]--;
                    r.order = -1;
                    r.goal = r.home;
                }
            }
        }
        occ.swap(reserved);
    }
    int forecast_dwell(int cell) const {
        return mp_mode==LEARNED ? int(std::lround(dwell_seen[m.node[cell]])) : service(cell);
    }
    void project(const Robot &r) {
        int c = r.pos, v = m.node[c], goal = r.goal, cursor = r.cursor;
        int64_t elapsed = 0;
        bool first = true;
        const auto &o = orders[r.order];
        while (elapsed <= 50) {
            if (c == goal) {
                bool unloading = !first || o.picked >= 0;
                elapsed += first && r.dwell_rem > 0 ? r.dwell_rem : unloading ? forecast_dwell(o.drop) : pick_dwell;
                if (elapsed > 50) break;
                if (!first || o.picked >= 0) {
                    if (elapsed > 0)
                        node_obs[v * NF + 6 + (elapsed <= 10 ? 0 : elapsed <= 25 ? 1 : 2)]++;
                    break;
                }
                first = false;
                goal = o.drop;
                continue;
            }
            int target = goal;
            if (first && r.guide_goal == goal && cursor + 1 < int(r.guide.size()))
                target = r.guide[cursor + 1];
            if (c == target) {
                cursor++;
                continue;
            }
            int d = m.direction(c, target);
            c = m.adj[c][d];
            if (c == target && target != goal)
                cursor++;
            elapsed += r.klass && (t + elapsed) % 2 == 1 ? 2 : 1;
            if (elapsed > 50)
                break;
            int u = m.node[c], bucket = elapsed <= 10 ? 0 : elapsed <= 25 ? 1 : 2;
            if (u != v)
                node_obs[u * NF + 3 + bucket]++;
            v = u;
        }
    }
    // Query only at actor boundaries. In-flight orders are either awaiting
    // assignment in active or attached to exactly one current robot.
    vector<float> causal_demand() const {
        constexpr int width = 9;
        vector<float> features(nodes * width);
        int total_pending = 0, total_wip = 0, busy_zones = 0;
        auto in_flight = [&](int id) {
            const auto &o = orders[id];
            ++features[m.node[o.drop] * width + 1];
            features[o.zone * width + 2] += o.klass;
        };
        for (int z = 0; z < m.zones; ++z) {
            for (int id : pending[z]) {
                const auto &o = orders[id];
                ++features[m.node[o.drop] * width];
                features[z * width + 3] += o.klass;
            }
            total_pending += pending[z].size();
            total_wip += wip[z];
            busy_zones += pending[z].size() + wip[z] > .5 * m.capacity[z];
        }
        for (int id : active) in_flight(id);
        int idle = 0, idle_heavy = 0, heavy = 0;
        for (const auto &r : robots) {
            heavy += r.klass;
            if (r.order < 0) {
                ++idle;
                idle_heavy += r.klass;
            } else {
                in_flight(r.order);
            }
        }
        for (int v = 0; v < nodes; ++v) {
            auto *f = &features[v * width];
            f[0] /= m.capacity[v];
            f[1] /= m.capacity[v];
            if (v < m.zones) {
                int q = int(pending[v].size());
                f[2] /= m.capacity[v];
                f[3] /= 1 + q;
                f[4] = float(total_pending - q) / n;
                f[5] = float(total_wip - wip[v]) / n;
                f[6] = float(busy_zones - (q + wip[v] > .5 * m.capacity[v])) / m.zones;
            }
            f[7] = float(idle) / n;
            f[8] = float(idle_heavy) / std::max(1, heavy);
        }
        return features;
    }
    void observe() {
        if (mp_mode==LEARNED) observe_anchors();
        std::fill(node_obs.begin(), node_obs.end(), 0);
        for (auto &r : robots) {
            int v = m.node[r.pos];
            auto f = &node_obs[v * NF];
            f[0]++;
            if (r.order < 0) {
                f[14]++;
                f[17 + r.klass]++;
            } else {
                f[19]++;
                if (r.dwell_rem > 0) {
                    f[21]++;
                    f[22] += r.dwell_rem;
                }
                project(r);
            }
        }
        for (int z = 0; z < m.zones; z++) {
            auto f = &node_obs[z * NF];
            f[9] = pending[z].size();
            f[10] = short_arr[z] - long_arr[z];
            for (int k : pending[z]) {
                float age = t - orders[k].arrival;
                f[11] += age;
                f[12] = std::max(f[12], age);
                f[15 + orders[k].klass]++;
            }
            if (f[9])
                f[11] /= f[9];
            f[20] = wip[z];
        }
        for (int id : active)
            node_obs[orders[id].zone * NF + 13]++;
        // Nearby class supply includes adjacent macros once, irrespective of the number of portals.
        vector<std::array<float, 2>> supply(nodes);
        for (int v = 0; v < nodes; v++)
            supply[v] = {node_obs[v * NF + 17], node_obs[v * NF + 18]};
        for (auto &e : m.edges) {
            auto f = &node_obs[e.from * NF];
            f[17] += supply[e.to][0];
            f[18] += supply[e.to][1];
        }
        for (int v = 0; v < nodes; v++) {
            auto f = &node_obs[v * NF];
            if (f[21] > 0) f[22] /= f[21];
            if (f[0] > 0) f[21] /= f[0];
            f[0] /= m.capacity[v];
            int eligible = std::accumulate(ntries[v].begin(), ntries[v].end(), 0);
            f[1] = std::accumulate(ndead[v].begin(), ndead[v].end(), 0) / float(std::max(1, eligible));
            f[2] = std::accumulate(nconf[v].begin(), nconf[v].end(), 0) / float(WINDOW * m.capacity[v]);
            f[14] = f[17] + f[18];
            f[15] /= 1 + f[14];
            f[16] /= 1 + f[18];
        }
        for (int i = 0; i < int(m.edges.size()); i++) {
            auto &e = m.edges[i];
            auto f = &edge_obs[i * EF];
            f[0] = eflow[i];
            f[1] = eflow[e.reverse];
            f[2] = edemand[i] / e.capacity;
            f[3] = e.capacity;
        }
    }
    void step(int method, double param, const int *quotas, const float *prices,
              bool targets = false, int guard = 0, float age_weight = 0, float class_penalty = 0,
              bool use_freeing = true) {
        require(method >= 0 && method <= EXTERNAL && std::isfinite(param) && param >= 0 &&
                    param <= 10000,
                "invalid controller parameter");
        if (prices) {
            for (int v = 0; v < nodes; v++)
                require(std::isfinite(prices[v]) && prices[v] >= 0 && prices[v] <= 1e5,
                        "invalid shadow price");
            std::copy(prices, prices + nodes, price.begin());
        }
        if (method == EXTERNAL)
            require(quotas != nullptr, "missing spatial quotas");
        if (fault_enabled && (t == fault_start || t == fault_end))
            station_dwell_override[bank0_node] = t == fault_start ? fault_dwell : -1;
        if (release_period > 1 && t % release_period != 0) { /* hold arrivals */ }
        else if (mp_mode) admit_phase();
        else if (gate) admit_multi();
        else if (targets) admit_targets(quotas, guard, age_weight, class_penalty, use_freeing);
        else admit(method, param, quotas);
        assign(method);
        move();
        t++;
        ingest();
        sense_resource_pipeline();
        observe();
    }
};
} // namespace wh
