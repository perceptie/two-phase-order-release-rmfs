# Proofs and implementation checks for two-phase order release

This file links the manuscript results to the counting arguments, additional transfer results and executable checks. The proof sections use names so that each claim can be read separately.

| Manuscript result | Where to check it here | Data or executable evidence |
|---|---|---|
| Proposition 1, residual fleet and waiting | Fleet capacity and backlog | [Symbolic and native checks](verify_proofs.py) |
| Theorem 2, reopening and inherited releases | Service observations and commitment bounds | [First possible admission](../scripts/queue_floor.py) |
| Theorem 3, conditional minimum | Aggregate queue at fixed service history | [Event records](../data/events) and [local obligations](verify_extensions.py) |
| Proposition 4, four destination rules | Fees, alternative rules and tardiness | [Penalty intervals](../scripts/penalty_regions.py) |
| Appendices A–C | Concentration, mean work, finite demand, fluid comparison and priorities | [Check inventory](#verification-record) |

A simulation tick is the unit of time. The study measures a retrieval through unloading. The analytical service history for the queue result retains the original counts of pickups and deliveries, including the events at the current review. The comparison between operating policies allows those counts to change.

## State, event clock and implementation

Let $\mathcal Z$ be the pickup zones, $\mathcal W$ the nonempty workstation banks, $N$ the fleet, and $S_w$ the number of station cells at bank $w$. Use $[x]_+=\max(x,0)$. An arrival belongs permanently to its **primary** bank for customer-cohort reporting. At release a policy may select a different **committed** bank. The committed station is then fixed through delivery. For a given origin and destination, partition undelivered orders into pending $Q$, released and unassigned $U$, assigned and unpicked $I$, and loaded $L$. For pending orders the destination index is the primary bank. For released orders it is the committed bank. The two labels coincide in the fleet capacity calculation.

Write $P=U+I$, $R=P+L$, $F=I+L$ and $B=Q+R$. Subscripts indicate summation over omitted indices, $X_z=\sum_wP_{zw}$ is an origin's pickup reservation and $H_w=L_w+\alpha P_w$ is a station bank's weighted reservation. A released but unassigned order counts once in $R$ and uses no robot. An assigned order uses one distinct robot until delivery. Counts and caps are integers, except the weighted count $H_w$. The analytical weight throughout is **$0<\alpha\le1$**. Implemented phase-control weights are $1$ and binary32 $0.35$ for PIBT and TG-PIBT respectively.

A boundary at $t$ follows ingestion for $t$ and precedes its release scan. A release or assignment stamps $t$. A pickup or delivery during motion stamps $t+1$. In a window starting at $s=0$, initial backlog includes events through its opening boundary. $A(h),D(h)$ then count external arrivals and deliveries in $(0,h]$. When charging robot-steps, sample the state immediately after assignments at $s$, before motion on $[s,s+1)$. This convention counts all active jobs, including those finishing that step. Sequential guard tests within the same scan see earlier admissions.

| Implementation | Semantics used |
|---|---|
| `src/rmfs_release/simulation.hpp` | `admit`, `release`, `assign`, `move`, `forecast_dwell` and `step` implement the event clock, per-origin WIP and global FIFO, entry-sampled service, and review clock. |
| `src/rmfs_release/phase.inc`, `resources.inc`, `interface.inc` | `alternative`, `admit_phase`, `observe_anchors`, `observe_drop`, `service`, `mp_config` and `tre_config` determine eligible committed choices, caps, station observations and disruption timing. |
| `src/rmfs_release/policy.py` and `release.py` | `MultiEpisode.features/controls` project normalized actions. `configure_release` passes the CONWIP limit as cap/fleet, sets review periods, and selects the fixed or flexible baseline. |
| `src/rmfs_release/metrics.py` | `measures` groups by original destination, compares initial and committed destinations, and computes elapsed order-to-delivery times. |

## Fleet capacity and backlog

Fix primary bank $f$ under **fixed binding**. Both global CONWIP and origin-only ZoneCap impose a release limit independently of the intended workstation. Suppose caps are fixed, the initial state respects them, and $M_f(h)$ bounds the number of fault-bank deliveries in the window. Then

$$
 B_f(h)=B_f(0)+A_f(h)-D_f(h)\ge b(h):=[B_f(0)+A_f(h)-M_f(h)]_+,\qquad
 F_f(h)\ge f(h):=[b(h)-Q_f(h)-U_f(h)]_+ .
$$

The two release rules imply different upper limits and different opportunities for contention:

| Rule | WIP inequality | Upper limit on fault-assigned robots | Remaining healthy release capacity |
|---|---|---|---|
| Global CONWIP | $\sum_wR_w\le C_{\rm wip}$ | $F_f\le\min(N,C_{\rm wip})$ | $R_{\mathrm H}\le C_{\rm wip}-R_f$ |
| Origin-only ZoneCap | $\sum_wR_{zw}\le C_z^o$ for every $z$ | $F_f\le\min(N,\sum_z C_z^o)$ | $R_{z,\mathrm H}\le C_z^o-R_{zf}$ at each $z$ |

The final column bounds healthy commitments. Additional healthy admissions require residual space after existing healthy commitments are also charged. A global slot consumed by a fault order is unavailable everywhere. An origin slot constrains healthy arrivals sharing that origin. The native CONWIP scan releases the first eligible order IDs up to the global residual, with $C_{\rm wip}=\operatorname{lround}(N\,\mathrm{param})$. The native ZoneCap scan tests the origin's released but undelivered `wip[z]` at each candidate. Its scalar implementation is the equal-cap case of the displayed per-origin bound.

**Proof.** Add the four order populations. Only external arrival and delivery change their sum. Since $B_f=Q_f+U_f+F_f$, the two lower bounds follow. Replacing $Q_f,U_f$ by known upper bounds yields a prior lower bound on commitments of robots. Each assignment uses a distinct robot and a previously reserved WIP slot. Induction over releases and deliveries gives the two WIP inequalities and the corresponding fleet bounds. Saturated fault slots can coexist with zero healthy losses when healthy jobs use other origin slots and unused robots. A positive fault backlog alone supplies no positive lower bound on healthy waiting.

During a fault, if every new service at $f$ samples dwell $d_f>0$ and at most $S_f$ services can run simultaneously, a conservative discrete bound is
$M_f(h)=S_f+S_f\lfloor h/d_f\rfloor$ for $h>0$, with $M_f(0)=0$. At most $S_f$ carry-in jobs can complete, and each newly started, completed job occupies $d_f$ station-ticks at its cell. With no carry-in the first term drops. If every consecutive completion at a cell is separated by at least $d_f$, $S_f\lceil h/d_f\rceil$ is also valid. These assumptions specify the entire service window. In a sustained fluid overload with $A_f(h)\ge\lambda_fh$ and $M_f(h)=\mu_fh$, backlog grows at least at rate $\lambda_f-\mu_f$ until the input condition changes.

**Healthy-cohort bound.** Suppose each healthy completion consumes at least $\ell\ge1$ assigned robot-steps, and $i_0$ initial healthy assignments may bring pre-window work. Define

$$
 u(h)=i_0+\left\lfloor\frac{\sum_{s=0}^{h-1}(N-f(s))}{\ell}\right\rfloor,\qquad
 v(s)=[B_{\mathrm H}(0)+A_{\mathrm H}(s)-u(s)-(N-f(s))]_+ .
$$

At most $N-f(s)$ robot-steps at $s$ can serve healthy jobs. Every healthy job completed without carry-in charges $\ell$ or more distinct robot-steps to this window. Thus $D_{\mathrm H}(h)\le u(h)$. At time $s$, healthy backlog is $B_{\mathrm H}(0)+A_{\mathrm H}(s)-D_{\mathrm H}(s)$, of which at most $N-f(s)$ jobs have a robot. Hence healthy unassigned waiting occupies at least $\sum_{s<h}v(s)$ order-ticks. Relative to a specified healthy counterfactual with $D_{\mathrm H}^{0}$ deliveries and $V^0$ unassigned waiting, the positive delivery shortfall and positive waiting increment are bounded below by $[D_{\mathrm H}^{0}(h)-u(h)]_+$ and $[\sum_{s<h}v(s)-V^0]_+$ respectively. These are finite-window inequalities. Eventual mean delay requires a specified cohort and complete follow-up. ∎

## Concentration and mean work

**Two-phase guard.** In the two-phase modes, a candidate that reaches its guard at a review tick and selects bank $w$ is eligible precisely when
$$
 R_{\rm tot}<C_{\rm tot},\qquad X_z<c_z,\qquad H_w<K_w.
$$
The global, pickup and bank tests apply before release. The ranked path can prefilter initially ineligible candidates. Ordering and changing headroom affect which of the eligible candidates actually enter. For fixed $z,w$, release changes $(X_z,H_w)$ by $(1,\alpha)$, pickup by $(-1,1-\alpha)$, and delivery by $(0,-1)$. Assignment has zero reservation increment.

**Proof of strict complementarity.** With $c_z=1$, a nonbinding global limit, no bank limit and enough compatible robots, a sequence of pickups to the same bank frees the single pickup slot after every pickup. Delay deliveries until $N$ compatible orders are loaded. From empty, an additional bank cap $K_w=N-1$ with $\alpha=1$ and $N>1$ excludes that state. Conversely, delay all pickups, let the global cap be nonbinding, and send from one origin to multiple nonempty stations. At bank $w$ the $(j+1)$st reservation with $j$ already present enters iff $\alpha j<K_w$. Exactly $\lceil K_w/\alpha\rceil$ pre-pick jobs fit at that bank. Up to $\min(N,\sum_w\lceil K_w/\alpha\rceil)$ can therefore be *assigned* to pickup in the common origin if dispatch is feasible. A smaller positive integer pickup cap excludes that concentration. These constructions concern feasible order trajectories and compatible assignments with sufficient space and time. They do not assert a particular experimental run reaches them. For $\alpha<1$, promotions can raise $H_w$ after release even without any new order. ∎

**Balanced occupation.** In a stable or regenerative lossless stream, take finite mean release-to-pick duration $\tau_{\mathrm p,w}$ and pick-to-delivery duration $\tau_{\mathrm l,w}$, including relevant queueing and service. Assume that boundary contributions to time-averaged phase occupation vanish. For long-run delivered throughput $x_w$,
$$
 \bar H_w=x_w(\alpha\tau_{\mathrm p,w}+\tau_{\mathrm l,w}),\qquad
 \bar R_w=x_w(\tau_{\mathrm p,w}+\tau_{\mathrm l,w}).
$$
Indeed, summing the ticks each order spends in each phase and dividing by the window length gives the respective mean occupancies. Multiplying the first phase by $\alpha$ and adding gives the first identity. This is the occupation argument in [Little (1961)](https://doi.org/10.1287/opre.9.3.383). With common nonzero total phase duration and symmetric mean released WIP $\sum_w\bar R_w=\eta N$, a hard weighted budget must satisfy
$$
 C_w\ge\bar H_w=\frac{\eta N}{|\mathcal W|}
 \frac{\alpha\tau_{\mathrm p}+\tau_{\mathrm l}}{\tau_{\mathrm p}+\tau_{\mathrm l}}.
$$
For an assigned-fleet target, released WIP also includes unassigned work. Equality at the same target requires zero mean released-unassigned occupation. For a constant integer **admission threshold** $K$ from empty, the distinct necessary condition for mean commitment $r=\eta N/|\mathcal W|$ is $\lceil K/\alpha\rceil\ge\lceil r\rceil$, equivalently $K>\alpha(\lceil r\rceil-1)$. The next section proves the release bound.

**Saturated apron.** If $S_w$ identical work-conserving cells achieve $x_w=S_w/d_w$, the baseline has loaded travel mean $\tau_{\rm travel}$ and no apron waiting, and $\Delta_{\rm buf}\ge0$ is a chosen allowance in weighted orders, the mean-occupation design reference is
$$
 \overline C_w^{\rm apron}
 =\frac{S_w}{d_w}\left(\tau_{\rm travel}+d_w+\alpha\tau_{\mathrm p,w}\right)+\Delta_{\rm buf}.
$$
Substitute the baseline residence times in the occupation identity. At fixed throughput and nonqueue times, an additional mean apron delay $a$ increases mean occupation by $aS_w/d_w$. An enforced mean budget at this reference allows $a\le\Delta_{\rm buf}d_w/S_w$. A burst of $S_w+1$ simultaneous loaded arrivals can still form a queue even with arbitrarily small long-run mean occupancy. Hence this is a sizing reference under the stated operating assumptions. ∎

## Service observations and commitment bounds

**Observable service history.** Initialize $e_w=4$. A completed unload with realized duration $d$ sets $e_w\gets0.75e_w+0.25d$, in robot iteration order for simultaneous completions. At boundary $t$ let $s_i,r_i(t)$ be the entry stamp and remaining dwell of robot $i$ during an unload. In the dwell-adaptive gate
$$
 \widehat d_w(t)=\max\left(\{e_w(t)\}\cup
 \{t-s_i+r_i(t):i\text{ unloading at }w,\ r_i(t)>0\}\right),\quad
 q_w(t)=\min(1,4/\max(4,\widehat d_w(t))),\quad
 K_w(t)=\max(4,\operatorname{lround}(b_wq_w(t))).
$$
In code, dwell, the division and the product use binary32, and `lround` rounds a positive half tie upward. An in-progress unload exposes its sampled duration through elapsed plus remaining. After recovery the EWMA may still exceed the current entry duration.

**(a) Causal coupling.** Couple two executions of the same ResMP or ResMP2 controller on identical initial observable state, external orders, weights, policy noise, deterministic numerical inference and planner tie-breaking. This premise is substantive. It need not hold for independently executed GPU runs. FlowGate-v4 and some heuristic forecasts can access the current service setting directly. Change only the scheduled station service duration. Let $t_*$ be the first boundary with an entry that sampled different durations, taking $+\infty$ if no such entry occurs. All observable states at $t<t_*$ and all decisions from an equal prefix prior to the first unequal entry coincide.

*Proof.* At an equal boundary `MultiEpisode.features` and `controls` receive identical inputs. A common action gives identical eligibility, scores, assignments and motion until the next service entry. `step` can change a hidden station override before release. For these two controllers `forecast_dwell` in projection and shortage reads the observation, and `admit_phase` takes precedence over the legacy look-ahead branch of `admit_targets`. Jobs already dwelling use their saved counters. A physical unload entry samples `service(o.drop)` and stores the result. Therefore ingestion, remaining counts, EWMA and observation agree until the stated boundary. Induction proves the coupling. A deterministic remaining-service counter is an observation at entry. A physical installation lacking this counter would require a different observation model. ∎

**(b) Exact count barrier.** Let $K_w(t)\le k$ on every release test of bank $w$ in an interval, with positive integer $k$. Starting with $R_w(u)$ existing commitments, the uniform real-arithmetic bound at subsequent boundaries, including the boundary after the final test, is
$$
 R_w(t)\le M_w=\max\{R_w(u),\lceil k/\alpha\rceil\}.
$$
*Proof.* $H_w=\alpha R_w+(1-\alpha)L_w\ge\alpha R_w$. A release needs $H_w<K_w(t)\le k$, so its integer post-release count satisfies $R_w+1\le\lceil k/\alpha\rceil$. Assignment and promotion preserve $R_w$, and delivery decreases it. Induct over individual admissions. The ceiling is tight from empty for a constant $k$ if all work can remain pre-pick and other caps allow that many reservations. A cap reduction inherits prior commitments. If a measured $\widehat d_w(t)\ge d_f\ge4$ persists at release ticks and $b_w\le b^+$, use $k=\max(4,\operatorname{lround}(b^+\min(1,4/d_f)))$ with the same machine rounding as the implementation. A single slow service supplies no guarantee of persistent slow observations. For disrupted banks $\mathcal D$, at least $[N-\sum_{w\in\mathcal D}M_w]_+$ robots are free of disrupted assignments. Some may already be carrying healthy work. A healthy eligible order that reaches its turn can bypass an older blocked order if its global, pickup and selected-bank headroom survive the scan.

For a general machine weight, the guard-specific integer barrier is one plus the maximum $l+p$ passing the actual floating-point comparison over feasible representable counts. In the checked range $k=4,\ldots,512$, the real ceilings for $1,7/20$ are also sharp for the deployed binary32 weights. For $h=\lceil k/\alpha\rceil$, the verifier tests every split $l+p=h$, plus the pure-predecessor $p=h-1,l=0$. The latter passes and every split on the shell fails. Coordinatewise monotonicity extends rejection to every larger count. The test covers separately rounded and fused multiply-add evaluation. For instance, $\alpha=0.35$, $k=6$ permits 18 pre-pick commitments. Subsequent promotions can leave all 18 loaded. The bound concerns order count at the committed bank. ∎

**(c) Finite drainage.** Assume a finite order stream ending at $T=T_{\rm arr}$, positive global and pickup caps and at least one feasible positive-cap station choice per pending order when resources are empty. Continue operating beyond the reporting horizon. Suppose along this execution any nonempty released system delivers some order within at most $B_d<\infty$ further steps (including compatible dispatch if needed). Assume a scan within at most $P_{\rm rev}$ steps whenever pending work remains, with $P_{\rm rev}=1$ for the two-phase policies under study. Every remaining order is delivered in finite time.

*Proof.* Start immediately at the boundary $T=T_{\rm arr}$, after ingestion of the last arrivals. Let $n$ be the total undelivered population and $p$ the pending population. Both are nonnegative integers and $p\le n$. With no further arrivals, release decreases $p$ at fixed $n$ and delivery decreases $n$. Other transitions preserve $(n,p)$. Whenever $n>p$, the delivery-progress hypothesis yields a decrease of $n$ within $B_d$. Whenever $n=p>0$, all reservations are empty. At the next scan the initially eligible set contains a candidate, and the first such candidate is admitted even if its age is below 260. This decreases $p$ or is followed immediately by delivery. Thus $(n,p)$ strictly decreases lexicographically at progress events. At ordinary motion ticks it may stay constant. With $m=n(T)$, the natural-number rank $(m+1)n+p$ proves termination. Moreover each nonempty state supplies a delivery within $P_{\rm rev}+B_d$, so $T+m(P_{\rm rev}+B_d)$ is a conservative completion bound. No age grace period is required. Collision freedom alone supplies no uniform delivery time $B_d$. ∎


### Reopening and the decay of inherited work

Take the boundary $u^-$ after completions and new arrivals, before the scan. Write $J(u,t]$ for pickup completions at orders bound for this bank, $D(u,t]$ for deliveries and $E[u,t]$ for releases through scan $t$. For any positive weight $\alpha\le1$,

$$
 R(t^+)=R(u^-)+E[u,t]-D(u,t],\qquad
 H(t^+)=H(u^-)+\alpha E[u,t]+(1-\alpha)J(u,t]-D(u,t].
$$

If the first admission occurs at $\tau\in[u,t]$, then the release term is zero immediately before that admission. The strict test requires

$$
 D(u,\tau]>H(u^-)-K(\tau)+(1-\alpha)J(u,\tau].
$$

The threshold can change before reopening. A single value $K^+$ is valid in the weaker inequality only if it bounds the thresholds over the stated window. If no order enters, the inherited count decreases exactly by the deliveries. Otherwise, at the last admission at $s\in[u,t]$, the gate tests $\alpha(R(s^+)-1)+(1-\alpha)L(s^+)<K(s)$. Subsequent deliveries only reduce the resulting stock. Thus

$$
 R(t^+)\le\max\{R(u^-)-D(u,t],\lceil K^+/\alpha\rceil\}.
$$

### Aggregate queue at fixed service history

Assume an initially empty bank with a fixed destination for every order. Fix arrivals, pickups, deliveries and limits on a feasible path. Let $\mathcal A_t,\mathcal D_t,\mathcal E_t$ be cumulative arrivals, deliveries and releases through scan $t$. Let $a(t)$ be new arrivals, $B(t)=\mathcal A_t-\mathcal D_t$ and $L(t)$ be loaded orders. At every review the aggregate model can release pending work, ignoring identity, pickup-zone constraints, matching, motion and endogenous changes in service.

The $j$th pre-pickup commitment at a fixed loaded count can enter just when $L(t)+\alpha(j-1)<K(t)$. The last total count that can result from an admission is bounded by

$$
 C_t^L=L(t)+\left\lceil [K(t)-L(t)]_+/\alpha\right\rceil .
$$

For $L(t)\ge K(t)$ no order can enter. Earlier commitments are retained even if they exceed this expression. A scan with no release preserves the cumulative count. Otherwise the final cumulative count is at most $\mathcal D_t+C_t^L$. Hence the monotone recursion

$$
 \mathcal E^*_{-1}=0,\qquad
 \mathcal E^*_t=\min\{\mathcal A_t,\max\{\mathcal E^*_{t-1},\mathcal D_t+C_t^L\}\}
$$

dominates every feasible cumulative release sequence by induction. It is nondecreasing. In particular, the feasible history used for comparison has already supplied all pickups stamped $t$ **before** the current release scan. Therefore $\mathcal E^*_{t-1}\ge\mathcal D_t+L(t)$ also holds. Positive increments have enough arrivals and finish within the release ceiling. Every preceding admission in the same scan passes the strict test. This sequence is feasible in the aggregate model. Subtracting it from cumulative arrivals gives

$$
 q_{-1}=0,\qquad q_t=\min\{q_{t-1}+a(t),[B(t)-C_t^L]_+\}.
$$

This sequence attains the pointwise minimum and therefore minimizes the sum of waiting counts on every prefix. Over a complete history, $\sum_t Q(t^+)=\sum_i(e_i-a_i)$. Replaying the observed paths in [queue_floor.py](../scripts/queue_floor.py) compares those totals and verifies the feasible constructed releases. A different policy could change the service path itself. The difference from the conditional minimum only measures slack given the path.

### Comparing two release histories

Let $M(X,K)$ be the sum of the conditional minima over one path of aggregate arrivals, pickups and deliveries $X$ under threshold sequence $K$. At every scan a larger threshold weakly increases the ceiling and, by induction, weakly decreases the pending minimum. In particular, if the adaptive thresholds satisfy $K_A\le b$ at all reviews, the observed Adaptive history remains feasible in the aggregate calculation at constant nominal threshold $b$. For the Static path $X_S$ and Adaptive path $X_A$, write $e_j=\sum_t Q_j(t^+)-M(X_j,K_j)$ with $K_S=b$. Then

$$
 \sum_t(Q_A-Q_S) =
 [M(X_A,K_A)-M(X_A,b)]+[M(X_A,b)-M(X_S,b)]+e_A-e_S.
$$

The first difference is nonnegative. The second compares two recorded paths under a common nominal threshold. It may have either sign. The last term measures changes in slack. Each term is calculated per paired stream and divided by the original number of bank 0 orders before averaging. This ordered decomposition concerns the pending stock only. The mixed term $M(X_A,b)$ is a relaxed count calculation, with no rerouting or new service simulation.

## Projection, transfer and fluid comparison

**(a) Residual projection.** On a finite supported layout with $|\mathcal W|>0$, the bank anchor is $a_w=C_{\rm base}|\mathcal Z|/|\mathcal W|$. Let $g$ be the observed price gate and $u_w\in[0,1]$ the normalized bank head. For finite valid actions and representable caps, the nominal bank cap equals

$$
 b_w=\begin{cases}
 \max(4,\operatorname{rint}(a_w(0.55+0.70u_w))), & g>0,\\
 \max(256,\operatorname{rint}(4a_w)), & g=0.
 \end{cases}
$$

Here `rint` has the implementation's ties-to-even convention. The upper bound is attained by evaluating the live branch at $u_w=1$, or by the neutral branch when $g=0$. For both branches together take the larger of these two projected integer bounds, evaluating the products at the implementation precision. By monotonicity, any trained weights producing a valid normalized output satisfy it. Applying the dwell map and the count bound above yields an order-count envelope. The live multiplier lies in $[0.55,1.25]$ in real arithmetic, with represented endpoints in machine arithmetic. The pickup multiplier is $0.4+1.6u_z$ when live and `upper` applies when neutral. The gate's pressure feature uses pending demand and the unrounded dwell-adjusted anchor. The eventual admission check uses $H_w$ and the rounded cap. The factor 1.25 therefore describes the continuous live bank multiplier only. ∎

**(b) Necessary two-choice transfer.** Consider a closed pair of stations with fixed primary inflows $\lambda_0,\lambda_1$, service ceilings $\mu_0,\mu_1>0$, no losses or third-bank transfers, and well-defined long-run rates. Pending and committed counts by primary and final station are $o(t)$. Write $y$ for the net rate primary $0$ to station $1$ minus the reverse rate. The delivered rates satisfy
$$
 x_0=\lambda_0-y,\quad x_1=\lambda_1+y,\qquad
 \lambda_0-\mu_0\le y\le\mu_1-\lambda_1 .
$$
*Proof.* Write conservation for each primary-to-committed class, divide by time, and discard its sublinear boundary term. Feasible service requires $0\le x_i\le\mu_i$ and gives the interval shown, together with $-\lambda_1\le y\le\lambda_0$. For $\lambda_0>\mu_0$, stable operation requires positive net relief. Exactly $y=\lambda_0-\mu_0$ holds iff $x_0=\mu_0$. A backup with additional slack need not select that endpoint. For instance, take deterministic service times 4 and 1, all orders primary 0 at $10j,10j+1,10j+2$, shortest committed queue with primary winning ties, and no travel delay. Complete work before processing arrivals at each boundary. The first arrival chooses 0 and both later arrivals choose 1 while 0 is still occupied. Both stations empty before the next period. The net transfer $2/10$ exceeds $3/10-1/4=1/20$. The condition concerns a closed pair. A same-side neighbor relation on six stations need not form reciprocal closed pairs. ∎

**(c) Ideal fluid.** Assume absolutely continuous nonnegative backlogs $q_i$, positive constant normalizers $c_i$, both queues available to every arrival, constant aggregate input $\lambda$, unlimited buffers, zero transport delay and work-conserving service $\mu_i$ whenever $q_i>0$. Route all inflow to the minimum $q_i/c_i$ with feasible splitting at ties. If $\lambda<\mu_0+\mu_1$, fluid backlog reaches zero in finite time and stays there.

*Proof.* Put $s_i=q_i/c_i$, $V=\sum_i q_i^2/(2c_i)$, $\epsilon=1-\lambda/(\mu_0+\mu_1)>0$, and $m_\mu=\min_i\mu_i/\sqrt{c_i}>0$. The derivative exists almost everywhere. Routing charges $\lambda\min_i s_i$ to $\dot V$. Empty queues have zero $s_i$, so the service term remains valid at a boundary. Since the minimum is at most the capacity-weighted mean,

$$
 \dot V=\lambda\min_i s_i-\sum_i\mu_i s_i
 \le-\epsilon\sum_i\mu_i s_i
 \le-\epsilon m_\mu\sqrt{2V}.
$$

The second inequality follows by taking the one-norm of $(q_i/\sqrt{c_i})_i$, which dominates its Euclidean norm. Integrating on intervals with $V>0$ gives hitting time at most $\sqrt{2V(0)}/(\epsilon m_\mu)$. Absolute continuity and nonincrease imply invariance from zero. In the simulator `alternative` compares committed pipeline load under changing positive caps, enforces headroom and uses a $10^{-6}$ tolerance. Travel, review, binding and discrete blocking all remain in effect. The fluid conditions specify the scope of the stability conclusion. ∎

## Fees, alternative rules and tardiness

For $j\in\{1,2,A\}$ let the alternatives be fixed-destination Tier 1, two-choice Tier 2, and all-bank flexibility. Fix the policies, external order population, original cohort labels, deadline convention and exogenous conditions while varying the price of a switch. All required expectations are finite. Let $\theta_0\in(0,1)$ be the disrupted primary-bank share, $\bar W_{0j},\bar W_{\mathrm H j}$ the respective mean order-to-delivery delays (ticks), $T_j=E[(W_j-S)_+]$ mean order-level tardiness at SLA $S$, and $r_j$ the fraction of all orders reassigned from their primary workstation. Thus $r_1=0$ and $0\le r_j\le1$. A net transfer from the flow balance above, a percentage, and a reassignment fraction have different denominators or meanings. Use `rebounds/orders` or `rebind_pct/100` for $r_j$. In these policies a change of station at release is a change of bank. Group by primary destination even after reassignment. A cutoff that censors undelivered orders requires an explicit censoring estimand before estimating means. Completed-only cohorts can otherwise vary by policy.

Let $c_{\rm d}>0$ be cost per delay tick, $c_{\rm sla}\ge0$ additional cost per late tick and $c_{\rm sw}\ge0$ consolidation or routing cost per reassigned order. Set $\gamma=c_{\rm sla}/c_{\rm d}$ and $\rho=c_{\rm sw}/c_{\rm d}$. In tick-equivalent units,
$$
 A_j=\theta_0\bar W_{0j}+(1-\theta_0)\bar W_{\mathrm H j}+\gamma T_j,\qquad
 J_j=c_{\rm d}A_j+c_{\rm sw}r_j,\qquad J_j/c_{\rm d}=A_j+\rho r_j.
$$

**(a) Exact break-even cost.** Write $G_{12}=A_1-A_2$. If $r_2>0$,
$$
 \rho_{\rm sw}^{2\to1}=\rho_{\rm sw}^*=\frac{G_{12}}{r_2},
 \qquad c_{\rm sw}^*=c_{\rm d}\frac{G_{12}}{r_2}.
$$
*Proof.* $J_1-J_2=c_{\rm d}(G_{12}-\rho r_2)=c_{\rm d}r_2(\rho_{\rm sw}^*-\rho)$. Thus Tier 2 strictly dominates Tier 1 in expected cost iff $0\le\rho<\rho_{\rm sw}^*$. Equality gives indifference. If $G_{12}=0$ they tie only at zero and if $G_{12}<0$ fixed binding is strictly cheaper throughout the admissible price domain. If $r_2=0$, the difference is $c_{\rm d}G_{12}$ for every price and its sign alone decides. ∎

**(b) Disrupted relief, healthy spillover and priority weights.** Define the signed gains
$$
 D=\bar W_{01}-\bar W_{02},\qquad
 H=\bar W_{\mathrm H2}-\bar W_{\mathrm H1},\qquad
 U=T_1-T_2 .
$$
Their signs are empirical. Direct subtraction yields
$$
 G_{12}=\underbrace{\theta_0D}_{\text{disrupted relief}}
        -\underbrace{(1-\theta_0)H}_{\text{healthy spillover}}
        +\gamma U .
$$
At zero switching cost, if $(1-\theta_0)H>\theta_0 D$ the fleet-wide mean delay increases. The monetary service objective increases iff $(1-\theta_0)H>\theta_0D+\gamma U$. For instance, with two equally sized cohorts, delays $(200,0)$ under fixed binding and $(101,101)$ under Tier 2, mean delay rises from 100 to 101. For $S=150$ and $\gamma=1$, mean tardiness falls from 25 to zero, so the normalized service objective falls from 125 to 101.

For a VIP priority model, choose the convex order-level SLA loss $\phi(W)=W+\gamma(W-S)_+$ (or another specified convex delay loss in tick-equivalent units). Let $D_\phi$ be the decrease in $E[\phi]$ at the disrupted cohort and $H_\phi$ its increase at the healthy cohort. Weight their cohort contributions by $w_0>0,w_{\mathrm H}>0$, keep the reference price unit $c_{\rm d}$ and $w_0$ fixed, and put $\omega=w_{\mathrm H}/w_0$. The break-even price and slope are
$$
 \rho^*(\omega)=\frac{w_0}{r_2}\left(\theta_0D_\phi-\omega(1-\theta_0)H_\phi\right),
 \qquad \frac{d\rho^*}{d\omega}=-\frac{w_0(1-\theta_0)H_\phi}{r_2}.
$$
Thus higher relative VIP priority tightens the threshold linearly when healthy customers incur positive loss. It is flat for $H_\phi=0$ and increases for $H_\phi<0$. If only the SLA penalty is priority-weighted, keep the original mean-delay gain and add $\gamma w_0[\theta_0D_T-\omega(1-\theta_0)H_T]$, where $D_T,H_T$ are the corresponding cohort tardiness differences. In that convention only healthy tardiness spillover enters the priority slope. If weights are renormalized to sum to one as $\omega$ varies, $w_0=1/(1+\omega)$ also varies and the threshold in the original price unit is generally fractional-linear. Fixing the unit is necessary for the linear sensitivity statement. ∎

**(c) Exact marginal band and diminishing returns.** At fixed measured cohort effects and $r_2>0$,
$$
 \frac{\partial\rho^*}{\partial D}=\frac{\theta_0}{r_2},\quad
 \frac{\partial\rho^*}{\partial H}=-\frac{1-\theta_0}{r_2},\quad
 \frac{\partial\rho^*}{\partial\gamma}=\frac U{r_2},\quad
 \frac{\partial\rho^*}{\partial r_2}=-\frac{G_{12}}{r_2^2},\quad
 \frac{\partial\rho^*}{\partial\theta_0}=\frac{D+H}{r_2}.
$$
The beneficial signs for higher SLA price or lower reassignment fraction require $U>0$ or $G_{12}>0$, respectively. Changing the arrival mix can also change the underlying cohort outcomes. These are partial derivatives.

Suppose $0=r_1<r_2<r_A\le1$. The second marginal threshold is
$$
 L=\rho_{\rm sw}^{\mathrm{All}\to2}=\frac{A_2-A_A}{r_A-r_2},
 \qquad U_b=\rho_{\rm sw}^{2\to1}=\frac{A_1-A_2}{r_2}.
$$
The *weak* band is $[L,U_b]\cap[0,\infty)$ and the *strict* dominance set is
$$
 \boxed{\{\rho\ge0:L<\rho<U_b\}.}
$$
*Proof.* $J_1-J_2=c_{\rm d}r_2(U_b-\rho)$, while $J_A-J_2=c_{\rm d}(r_A-r_2)(\rho-L)$. Both differences must be strictly positive. A feasible strict price exists iff $U_b>\max(0,L)$. This is decreasing service benefit per additional reassignment together with positive value of the first increment. At an admissible lower endpoint the two flexible policies tie, and at an admissible upper endpoint the fixed and two-choice policies tie. If $L<0<U_b$, zero is admissible for strict dominance. If all options tie at one price, there is no strict band. As a numerical illustration only, $(A_1,A_2,A_A)=(100,80,75)$ and $(r_1,r_2,r_A)=(0,0.2,0.4)$ yield $25<\rho<100$. At $\rho=50$ the normalized costs are 100, 90 and 95.

There is no monotonicity guarantee for the realized fraction when choices expand. In full generality require $A_1-A_2>\rho r_2$ and $\rho(r_A-r_2)>A_2-A_A$. At equal flexible reassignment rates the latter reduces to $A_2<A_A$. If $r_A<r_2$, the all-versus-two inequality gives an upper bound $\rho<(A_2-A_A)/(r_A-r_2)$. These tests also cover $r_2=0$ without division. No ordering of simulated policies or numerical threshold for the warehouse follows until their paired outcomes are known. ∎

### Four competing rules and a fee fixed in advance

Include rule 3 with two nearest alternatives, keeping all four decision procedures fixed. Full access is evaluated with a specified selection rule. The full-access menu alone could reproduce the smaller menu's decisions under a different code path. Apply group shares, service losses and transfer rates **within stream** before averaging streams. Computing a separate fee per stream and then averaging the fees generally changes the answer.

For $0=r_1<r_2<\min(r_3,r_A)$ set

$$
 U_\rho=(A_1-A_2)/r_2,\qquad L_k=(A_2-A_k)/(r_k-r_2)\quad(k=3,A).
$$

Rule 2 is strictly cheapest at a nonnegative fee exactly when $\max(L_3,L_A)<\rho<U_\rho$. For a rival with an equal reassignment rate require $A_2<A_k$. Other rate orderings follow directly from $(r_k-r_2)\rho>A_2-A_k$.

A feasible fee exists for a given penalty if the three quantities $U_\rho$, $U_\rho-L_3$ and $U_\rho-L_A$ are positive. Each is affine in $\gamma$ and can be written $d_i+b_i\gamma$. A zero slope with nonpositive intercept rules out strict preference. Otherwise intersect

$$
 [0,\infty)\cap\left(\max_{b_i>0}(-d_i/b_i),\ \min_{b_i<0}(-d_i/b_i)\right)
$$

with the empty maximum and minimum set to $-\infty$ and $+\infty$. The left endpoint is an infimum. If all intercepts are positive then zero itself qualifies. An equal lower and upper endpoint gives no strict interval. An empty set receives an infinite entry penalty in the empirical distribution. For a fixed quoted fee use $d_k=\bar W_k-\bar W_2+\rho(r_k-r_2)$ and $b_k=T_k-T_2$ for $k\in\{1,3,A\}$. Even if sufficiently large penalties guarantee some supporting fee, a single quoted fee can fall outside the interval again.

[penalty_regions.py](../scripts/penalty_regions.py) checks all margins and an interior fee for every nonempty resample. The width in [paired_decisions.py](../scripts/paired_decisions.py) is restricted to fees in $[0,400]$ at zero penalty. The separate entry exercise allows all nonnegative fees. Both resample demand streams, keeping the four policies together.

## Verification record

The [extended checker](verify_extensions.py) adds 11 local Z3 obligations and 525,288 fixed-load guard evaluations at 262,644 triples of weight, threshold and loaded count. From the repository root use `python -B theory/verify_extensions.py`. Each split and fused result is checked against an integer comparison. Induction, model assumptions and the ideal fluid limit require the mathematical arguments above.

The numbered obligations correspond to the included checker. SymPy reduces exact-rational symbolic differences to zero on the stated domains. Each Z3 test first establishes satisfiability of its assumptions and then requires the assumptions plus the negated claim to be unsatisfiable. The finite checks enumerate the implemented guard boundaries. The induction, occupation limit and differential inequality arguments are given above.

From the proof directory, run the following command in an environment with SymPy, z3-solver and NumPy and a locally built simulator. Omitting `--native` runs the symbolic, SMT and binary32 checks without the simulator.

~~~sh
python3 verify_proofs.py --native
~~~

Rechecked with Python 3.12.14, SymPy 1.14.0 and Z3 5.5.0. **SymPy 20/20, Z3 31/31, binary32 508788/508788 (508782 guard + 6 dwell).** Six of six additional native smoke examples passed. The check uses the project’s public simulation wrapper and writes no experiment data.

| SymPy identity | Z3 obligation |
|---|---|
| S01 phase weighting — PASS | Z01 fault backlog and assignments — PASS |
| S02 release increment — PASS | Z02 global-cap residual — PASS |
| S03 promotion increment — PASS | Z03 origin-cap summation step — PASS |
| S04 delivery decrement — PASS | Z04 integral robot-time packing — PASS |
| S05 balanced occupation — PASS | Z05 healthy waiting integrand — PASS |
| S06 apron-buffer inversion — PASS | Z06 weighted guard — PASS |
| S07 elapsed plus remaining — PASS | Z07 pure pre-pick ceiling — PASS |
| S08 EWMA error contraction — PASS | Z08 balanced ratio bounds — PASS |
| S09 net-flow conservation — PASS | Z09 commitment barrier — PASS |
| S10 cohort decomposition — PASS | Z10 integer post-release bound — PASS |
| S11 break-even substitution — PASS | Z11 pickup conserves commitments — PASS |
| S12 cost gap factorization — PASS | Z12 progress rank from last arrival — PASS |
| S13 relief sensitivity — PASS | Z13 empty-system eligibility — PASS |
| S14 spill sensitivity — PASS | Z14 EWMA cannot exceed both samples — PASS |
| S15 SLA price sensitivity — PASS | Z15 live residual envelope — PASS |
| S16 reassignment sensitivity — PASS | Z16 transfer corridor — PASS |
| S17 relative priority slope — PASS | Z17 lower endpoint iff primary saturated — PASS |
| S18 fixed versus two — PASS | Z18 ideal-fluid drift — PASS |
| S19 all versus two — PASS | Z19 positive-orthant norm — PASS |
| S20 share sensitivity — PASS | Z20 strict break-even equivalence — PASS |
|  | Z21 zero reassignment — PASS |
|  | Z22 spillover loss — PASS |
|  | Z23 priority tightening — PASS |
|  | Z24 strict dominance band — PASS |
|  | Z25 boundary ties — PASS |
|  | Z26 equal-slope comparison — PASS |
|  | Z27 reverse slope — PASS |
|  | Z28 nonempty feasible band — PASS |
|  | Z29 necessary positive band width — PASS |
|  | Z30 feasible zero price — PASS |
|  | Z31 convex SLA priority slope — PASS |

| Finite or executable check | Result |
|---|---|
| F01. With each weight $1,7/20$ and each integer cap 4 through 512, all compositions on the first forbidden shell plus the last pure-predecessor state | 508,782 / 508,782 distinct weight/cap/state cases passed across 1,018 weight/cap pairs. Each shell state is tested under both separately rounded multiply-add and fused evaluation. |
| F02. Positive half tie, minimum cap, no slowdown, subnominal dwell and neutral-size cap | 6 / 6 passed. Inputs $(b,d)$ and expected effective caps were $(4,16):4$, $(24,16):6$, $(30,16):8$, $(256,16):64$, $(48,4):48$, $(48,2):48$. |
| N01. PIBT CONWIP+FlowTA 4 releases at tick 0 | PASS |
| N02. PIBT ZoneCap+FlowTA 8 releases at tick 0 | PASS |
| N03. PIBT equal observable prefix until first unequal service entry at 19 | PASS |
| N04. TG-PIBT CONWIP+FlowTA 4 releases at tick 0 | PASS |
| N05. TG-PIBT ZoneCap+FlowTA 8 releases at tick 0 | PASS |
| N06. TG-PIBT equal observable prefix until first unequal service entry at 19 | PASS |

The native trace uses a synthetic common stream of 24 orders, two origins, 80 robots on W-RMFS-6Z, seed 10002, pickup and nominal drop dwell 4. At the first tick the global cap is 4 or each origin cap is 4, respectively. The causal trace uses native learned mode, identical fixed action-derived caps 8/12 and no elastic binding. One replica has fault dwell 16 from the first review. The checker compares node and edge observations, order events, robot state, remaining dwell, resource observations and causal demand. The first difference at boundary 19 includes an unloading robot whose remaining service is 16 versus 4. These deterministic witnesses check simulator semantics and do not estimate a policy effect.

### Checking the implementation

The current [checksum list](../SHA256SUMS) identifies the distributed sources, including the native headers, Python controllers, metrics and this verifier. Build the shared library locally with `make -C src/rmfs_release` and run `python -B theory/verify_proofs.py --native`. The shared library is platform-dependent. The source checksums do not imply that a locally built binary is identical to the one used for the trajectory archive.
