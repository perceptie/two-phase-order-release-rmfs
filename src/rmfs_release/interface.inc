extern "C" int mp_config(Sim *s,int mode,const int *pk,const int *bk,int global,float alpha) {
    return guarded([&]{
        require(mode>=1 && mode<=11 && global>0 && alpha>0 && alpha<=1,"invalid resource mode");
        s->mp_mode=mode; s->alpha=alpha;s->total_limit=global;
        std::copy_n(pk,s->m.zones,s->pick_caps.begin());
        std::copy_n(bk,s->nodes,s->bank_caps.begin());
        return 0;
    });
}
extern "C" int mp_obs(Sim *s,float *out) {
    return guarded([&]{
        s->observe_anchors(); std::fill_n(out,4*s->nodes,0.f);
        for (int v=0;v<s->nodes;++v) {
            out[4*v]=s->pick_wip[v]; out[4*v+1]=s->bank_loaded[v]+s->alpha*s->bank_pre[v];
            out[4*v+2]=s->dwell_seen[v];
        }
        for (const auto &q:s->pending)
            for (int k:q) ++out[4*s->m.node[s->orders[k].drop]+3];
        return 0;
    });
}
extern "C" long long mp_bypasses(Sim *s) { return s->bypass; }

extern "C" int r3_elastic(Sim *s,int mode) {
    return guarded([&]{
        require(mode>=0 && mode<=5 && !s->active_bank_ids.empty(),"invalid elastic setup");
        for(int i:s->active_bank_ids) require(s->m.bank[i].size()==2,"binding requires two stations");
        if(mode==4 && s->nearest.empty()) s->prepare_nearest();
        s->elastic=mode;return 0;
    });
}
extern "C" int r3_dest(Sim *s,int *out) {
    return guarded([&]{for(auto &o:s->orders) out[o.id]=o.drop;return 0;});
}

extern "C" int tre_config(Sim *s,int review,int start,int end,int dwell,int fstart,int fend) {
    return guarded([&]{
        require(s->t==0 && review>0 && start>=0 && end>=start && dwell>=-1 &&
                fstart>=0 && fend>fstart,"invalid episode settings");
        s->release_period=review; s->steady_start=start; s->steady_end=end;
        s->fault_enabled=dwell>=0; s->fault_dwell=dwell; s->fault_start=fstart; s->fault_end=fend;
        return 0;
    });
}
extern "C" int tre_telemetry(Sim *s,long long *out) {
    std::copy(s->telemetry.begin(),s->telemetry.end(),out); return 0;
}
