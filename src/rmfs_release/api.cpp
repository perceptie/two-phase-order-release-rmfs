#include "simulation.hpp"
#include <cstring>

using namespace wh;
static thread_local std::string error;
template <class F> int guarded(F f) {
    try {
        return f();
    } catch (const std::exception &e) {
        error = e.what();
        return -1;
    }
}
template <class T> int copy_out(const vector<T> &values, T *out, int capacity) {
    if (out) {
        require(capacity >= int(values.size()), "undersized output");
        std::copy(values.begin(), values.end(), out);
    }
    return int(values.size());
}
extern "C" {
const char *wh_error() { return error.c_str(); }
int wh_map(int layout, int key, int *out, int len) {
    return guarded([&] {
        const auto &m = *geometry(layout);
        vector<int> data;
        switch (key) {
        case 0:
            data = {m.width, m.height, m.count, m.zones, int(m.type.size()), int(m.edges.size())};
            break;
        case 1:
            return copy_out(m.grid, out, len);
        case 2:
            return copy_out(m.node, out, len);
        case 3:
            return copy_out(m.type, out, len);
        case 4:
            return copy_out(m.capacity, out, len);
        case 5:
            return copy_out(m.parking, out, len);
        case 6:
            return copy_out(m.stations, out, len);
        case 7:
            for (auto &e : m.edges)
                data.insert(data.end(), {e.from, e.to, e.capacity, e.reverse});
            break;
        case 8:
            return copy_out(m.rack_zone, out, len);
        default:
            throw std::runtime_error("unknown map field");
        }
        return copy_out(data, out, len);
    });
}
void *wh_create_v2(int layout, int n, int planner, int seed, int hetero, const int *orders, int count,
                   int pick_dwell, int drop_dwell) {
    try {
        return new Sim(layout, n, planner, seed, hetero, orders, count, pick_dwell, drop_dwell);
    } catch (const std::exception &e) {
        error = e.what();
        return nullptr;
    }
}
void *wh_create(int layout, int n, int planner, int seed, int hetero, const int *orders, int count) {
    return wh_create_v2(layout, n, planner, seed, hetero, orders, count, 0, 0);
}
void wh_destroy(Sim *s) { delete s; }
int wh_step(Sim *s, int method, double param, const int *quotas, const float *prices) {
    return guarded([&] {
        s->step(method, param, quotas, prices);
        return s->t;
    });
}
// One action is held over an epoch. Sum queue area at the left tick boundary:
// an order arriving at t and delivering at t+1 contributes exactly one.
int wh_target_epoch_opts(Sim *s, const int *caps, const float *prices, int guard, float age_weight,
                         float class_penalty, int use_freeing, int ticks, int *out) {
    return guarded([&] {
        require(caps && prices && out && guard >= 0 && ticks > 0 && ticks <= 1000 &&
                std::isfinite(age_weight) && age_weight >= 0 && std::isfinite(class_penalty) &&
                class_penalty >= 0, "invalid target epoch");
        for (int z = 0; z < s->m.zones; ++z) require(caps[z] >= 0, "negative WIP target");
        for (int i = 0; i < ticks; ++i) {
            out[3*i] = s->arrived - s->delivered;
            s->step(EXTERNAL, 0., caps, i == 0 ? prices : nullptr, true, guard, age_weight,
                    class_penalty, use_freeing != 0);
            out[3*i+1] = s->arrived;
            out[3*i+2] = s->delivered;
        }
        return s->t;
    });
}
int wh_target_epoch(Sim *s, const int *caps, const float *prices, int guard, float age_weight,
                    float class_penalty, int ticks, int *out) {
    return wh_target_epoch_opts(s,caps,prices,guard,age_weight,class_penalty,1,ticks,out);
}
int wh_obs(Sim *s, int key, float *out, int len) {
    return guarded([&] {
        if (key == 4) return copy_out(s->causal_demand(), out, len);
        if (key == 3) return copy_out(s->short_arr, out, len);
        if (key == 1) return copy_out(s->edge_obs, out, len);
        if (key == 2) return copy_out(s->node_obs, out, len);
        require(key == 0, "unknown observation");
        if (out) {
            require(len >= s->nodes * LEGACY_NF, "undersized observation");
            for (int v = 0; v < s->nodes; ++v)
                std::copy_n(&s->node_obs[v*NF], LEGACY_NF, out + v*LEGACY_NF);
        }
        return s->nodes * LEGACY_NF;
    });
}
int wh_state(Sim *s, int key, int *out, int len) {
    return guarded([&] {
        vector<int> data;
        if (key == 0)
            for (auto &o : s->orders)
                data.insert(data.end(), {o.release, o.assign, o.picked, o.delivered, o.robot});
        else if (key == 1)
            for (auto &r : s->robots)
                data.insert(data.end(), {r.pos, r.klass, r.order, r.goal, r.home});
        else if (key == 2)
            data = {s->t, s->arrived, s->delivered};
        else if (key == 3)
            for (auto &r : s->robots) data.push_back(r.dwell_rem);
        else
            throw std::runtime_error("unknown state");
        return copy_out(data, out, len);
    });
}
// Probe fast path records a physical trace after every tick using the same step() as Python.
static int run_trace(Sim *s, int method, double param, int ticks, int zone, double *out, int stride) {
    return guarded([&] {
        require(ticks >= 0 && method >= 0 && method < EXTERNAL && zone >= 0 && zone < s->m.zones,
                "invalid rollout");
        for (int i = 0; i < ticks; i++) {
            auto before = s->attempts, failed = s->stalls;
            s->step(method, param, nullptr, nullptr);
            auto *row = out + i * stride;
            row[0] = s->t;
            row[1] = s->arrived;
            row[2] = s->delivered;
            row[3] = s->attempts - before;
            row[4] = s->stalls - failed;
            row[5] = s->last_active[zone];
            row[6] = s->last_stall[zone];
            row[7] = s->ntries[zone][(s->t - 1) % Sim::WINDOW];
            row[8] = s->active.size();
            row[9] = 0;
            for (auto &q : s->pending)
                row[9] += q.size();
            if (stride > 10) {
                auto f = &s->node_obs[zone*NF];
                row[10] = std::lround(f[0] * s->m.capacity[zone]);
                row[11] = std::lround(row[10] * f[21]);
                row[12] = f[19];
            }
            if (stride > 13) {
                for (int z = 0; z < s->m.zones; z++) {
                    auto f = &s->node_obs[z*NF];
                    row[13+z] = std::lround(f[0] * s->m.capacity[z]);
                    row[13+s->m.zones+z] = f[20];
                }
            }
        }
        return s->t;
    });
}
int wh_run(Sim *s, int method, double param, int ticks, int zone, double *out) {
    return run_trace(s, method, param, ticks, zone, out, 10);
}
int wh_run_v2(Sim *s, int method, double param, int ticks, int zone, double *out) {
    return run_trace(s, method, param, ticks, zone, out, 13);
}
int wh_run_zones(Sim *s, int method, double param, int ticks, int zone, double *out) {
    return run_trace(s, method, param, ticks, zone, out, 13 + 2*s->m.zones);
}
}

extern "C" int v2_config(Sim *s,int gate,int cp,int cb,float alpha,float eta,float gain) {
    return guarded([&] {
        require(gate>=0 && gate<=4 && cp>0 && cb>0 && alpha>0 && alpha<=1 && eta>=0 && gain>=0,"invalid gate config");
        s->gate=gate; s->pick_limit=cp; s->bank_limit=cb; s->alpha=alpha; s->eta=eta; s->routing_gain=gain;
        return 0;
    });
}
extern "C" int v2_dwell(Sim *s,int bank,int ticks) {
    return guarded([&] {
        require(bank>=0 && bank<s->nodes && s->m.type[bank]==2 && ticks>=-1,"invalid station dwell");
        s->station_dwell_override[bank]=ticks;
        return 0;
    });
}
extern "C" int v2_resources(Sim *s,int *out,int size) {
    return guarded([&] {
        vector<int> v={s->global_active};
        for (const auto *x : {&s->pick_wip,&s->bank_pre,&s->bank_loaded,&s->phys_pipe})
            v.insert(v.end(),x->begin(),x->end());
        return copy_out(v,out,size);
    });
}
extern "C" int v2_rhstats(Sim *s,long long *out) {
    out[0]=s->rh_plans; out[1]=s->rh_expanded; out[2]=s->rh_fallback; return 0;
}

extern "C" int v2_rh_detail(Sim *s,long long *out) {
    out[0]=s->assist_ticks; out[1]=s->assisted_steps;
    out[2]=s->rh_wall_ns; out[3]=s->rh_cpu_ns; return 0;
}

#include "interface.inc"
