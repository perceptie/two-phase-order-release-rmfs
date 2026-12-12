/* Linux-only timing of exported methods in the unchanged Stage 2 shared object.
   Count outer PIBT searches once, excluding recursive descendants as separate samples. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

static _Thread_local bool enabled;
static _Thread_local uint64_t totals[5];
static uint64_t ns(clockid_t id) {
    struct timespec t;
    clock_gettime(id, &t);
    return (uint64_t)t.tv_sec*1000000000 + t.tv_nsec;
}
static void *original(const char *symbol) {
    void *library = dlopen(getenv("STAGE3_ENGINE"), RTLD_NOW | RTLD_NOLOAD);
    void *fn = library ? dlsym(library, symbol) : NULL;
    if (!fn) { fprintf(stderr, "Stage 3 timer could not resolve %s\n", symbol); abort(); }
    return fn;
}
void eval_begin(int active) {
    for (int i=0;i<5;++i) totals[i]=0;
    enabled=active;
}
void eval_timers(uint64_t *out) {
    for (int i=0;i<5;++i) out[i]=totals[i];
}
void _ZN2wh3Sim4moveEv(void *self) {
    static void (*fn)(void *);
    if (!fn) fn=original("_ZN2wh3Sim4moveEv");
    if (!enabled) { fn(self); return; }
    uint64_t wall=ns(CLOCK_MONOTONIC), cpu=ns(CLOCK_THREAD_CPUTIME_ID);
    fn(self);
    totals[0] += ns(CLOCK_MONOTONIC)-wall;
    totals[1] += ns(CLOCK_THREAD_CPUTIME_ID)-cpu;
    ++totals[4];
}
bool _ZN2wh3Sim4planEii(void *self,int robot,int parent) {
    static bool (*fn)(void *,int,int);
    if (!fn) fn=original("_ZN2wh3Sim4planEii");
    if (!enabled || parent != -1) return fn(self,robot,parent);
    uint64_t wall=ns(CLOCK_MONOTONIC), cpu=ns(CLOCK_THREAD_CPUTIME_ID);
    bool result=fn(self,robot,parent);
    totals[2] += ns(CLOCK_MONOTONIC)-wall;
    totals[3] += ns(CLOCK_THREAD_CPUTIME_ID)-cpu;
    return result;
}
