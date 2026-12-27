from common import wh, configure, episode_settings

CONWIP, WLC, WAVE_BATCH, JSQ, E3 = "CONWIP", "WLC-Norm", "Wave-Batch", "JSQ-Bind", "Elastic3-AdaptiveDwell"

def configure_release(sim, method, end, cap, pick, bank, alpha, wave=120,
                      fault_dwell=-1, fault_start=200, fault_end=700, steady_start=200):
    review = 10 if method == WLC else wave if method == WAVE_BATCH else 1
    episode_settings(sim,end,review,fault_dwell,fault_start,fault_end,steady_start)
    if method == WLC:
        wh.check(wh.lib.v2_config(sim.handle,1,pick,bank,.5,0.,0.))
    if method == JSQ:
        wh.check(wh.lib.r3_elastic(sim.handle,5))
    if method == E3:
        configure(sim,6,pick,bank,alpha)
        wh.check(wh.lib.r3_elastic(sim.handle,4))
    if method in (CONWIP, JSQ):
        return "CONWIP+FlowTA", cap/sim.fleet
    if method in ("ZoneCap","Elastic2-Naive",WAVE_BATCH):
        return "ZoneCap+FlowTA", (64 if alpha == .35 else 60)
    return "Imm+FlowTA", 1.

