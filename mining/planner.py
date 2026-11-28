"""Model-based diffusion planner for a fight.

The question it answers, about once a second: "from this position, what
should each group of ours do for the next few seconds?" It does not
search unit orders (far too many). It generates a compact PLAN and lets
the per-unit reflexes (Stim, focus fire, kiting, diving tanks) carry it
out:

    for each of three groups (ground fighters, Siege Tanks, air fighters)
      - where the group's centre should be at K moments of the next
        `horizon` seconds (K x 2 numbers, as displacements from where
        it is now)
      - a leash: how far from its place a unit may go to fight
    = 3 x (2K + 1) numbers, 21 for K = 3.

How a plan is found (model-based diffusion, Pan et al. 2024; the
x0-form of the reverse process):

    start `chains` plans from pure noise
    for sigma from large to small:
        for each chain: draw `samples` plans around it with spread sigma,
        play every one in the fight simulator (mining/fightsim.py) on
        the GPU, weight them by exp(-cost / temperature), and move the
        chain to their weighted mean

That loop IS denoising: at spread sigma the weighted mean is the
Monte-Carlo estimate of E[clean plan | noisy plan] under the target
density p(plan) ~ exp(-cost), and stepping to it with a smaller sigma
is one reverse-diffusion step. No network is trained; the simulator
supplies the score. Several chains are kept apart so that two good but
different plans (go left / go right) are not averaged into a bad one;
the answer is the best chain after an independent re-test.

"Wins with high probability": every candidate is finally played `test`
times with different noise, against the enemy's attack-move, and scored
by mean - risk x standard deviation of the margin; the share of those
runs it comes out ahead in is reported as p_ahead. The plain reflex
controller (no plan) is always one of the candidates, so the planner
returns a plan only if it beats reflexes in the simulator.

    python -m mining.planner demo            # scenarios: reflex vs planned
    python -m mining.planner one NAME        # one scenario, verbose
    python -m mining.planner plays [NAME..]  # the playbook's choices

Cost: about 600 simulated fights per denoising step; a full plan is 2-4
s on the RTX 4080 today. That is fine in the arena (the game waits) and
too slow for every second of a real game until warm-starting and a
smaller state are added.
"""

from __future__ import annotations

import sys
import time as _time
from typing import Callable, Dict, List, Optional

import torch

from .fightsim import Sim

G = Sim.N_GROUPS


class Planner:
    def __init__(self, horizon: float = 9.0, K: int = 3, chains: int = 4,
                 samples: int = 64, steps: int = 6, sigma_max: float = 1.0,
                 sigma_min: float = 0.12, scale: float = 8.0,
                 temp: float = 0.4, tail: float = 36.0, test: int = 48,
                 risk: float = 0.5, seed: int = 0, min_gain: float = 0.15):
        self.H, self.K, self.C, self.S = horizon, K, chains, samples
        self.steps, self.smax, self.smin = steps, sigma_max, sigma_min
        self.scale, self.temp, self.tail = scale, temp, tail
        self.test, self.risk, self.min_gain = test, risk, min_gain
        self.dim = G * (2 * K + 1)
        self.gen = torch.Generator().manual_seed(seed)

    # plan vector <-> what the simulator takes
    def decode(self, Y: torch.Tensor):
        B = Y.shape[0]
        y = Y.view(B, G, 2 * self.K + 1)
        wp = self.scale * y[:, :, :2 * self.K].reshape(B, G, self.K, 2)
        leash = 1.5 + 13.5 * torch.sigmoid(1.2 * y[:, :, -1] + 0.5)
        return wp, leash

    def describe(self, Y: torch.Tensor) -> str:
        wp, leash = self.decode(Y.view(1, -1))
        names = ("infantry", "tanks", "air")
        out = []
        for g in range(G):
            pts = " -> ".join(f"({wp[0, g, k, 0]:+.0f},{wp[0, g, k, 1]:+.0f})"
                              for k in range(self.K))
            out.append(f"{names[g]}: {pts} leash {leash[0, g]:.0f}")
        return "; ".join(out)

    def _score(self, make: Callable[[int, int], Sim],
               Y: Optional[torch.Tensor], B: int, seed: int) -> torch.Tensor:
        """Margin of B rollouts: the plan for `horizon` seconds, then
        reflexes alone for `tail` seconds so that a plan is judged by
        the position it leaves, not only by what it killed."""
        sim = make(B, seed)
        sim.mark()
        if Y is not None:
            wp, leash = self.decode(Y.to(sim.dev))
            sim.set_plan(wp, leash, self.H)
        sim.advance(self.H)
        sim.plan = None
        # ... then reflexes until the fight is over (at most `tail`
        # seconds). The first version stopped 6 s after the plan and
        # scored the position; in the game it then chose to walk away
        # from fights, because a half-finished retreat looks fine at
        # 15 s and is a rout at 30.
        steps = int(self.tail / sim.dt)
        for k in range(steps):
            sim.step()
            if k % 8 == 7 and bool(sim.done.all()):
                break
        return sim.soft_margin()

    def plan(self, make: Callable[[int, int], Sim],
             warm: Optional[torch.Tensor] = None, verbose: bool = False
             ) -> Dict:
        """make(B, seed) -> a Sim holding B copies of the position now."""
        C, S, D = self.C, self.S, self.dim
        t0 = _time.time()
        mean = self.smax * torch.randn(C, D, generator=self.gen)
        mean[0] = 0.0                               # one chain starts at
        if warm is not None:                        # "stay and fight"
            mean[1 % C] = warm
        ratio = (self.smin / self.smax) ** (1.0 / max(1, self.steps - 1))
        sigma = self.smax
        for it in range(self.steps):
            eps = torch.randn(C, S, D, generator=self.gen)
            Y = (mean[:, None, :] + sigma * eps).clamp(-2.5, 2.5)
            Y[:, 0, :] = mean                       # keep the chain itself
            m = self._score(make, Y.view(C * S, D), C * S, 1000 + it)
            m = m.view(C, S).cpu()
            cost = -m
            lo = cost.min(dim=1, keepdim=True).values
            sd = cost.std(dim=1, keepdim=True).clamp(min=1e-4)
            w = torch.softmax(-(cost - lo) / (self.temp * sd), dim=1)
            mean = (w[:, :, None] * Y).sum(dim=1)
            if verbose:
                print(f"   sigma {sigma:.2f}: best margin per chain "
                      + " ".join(f"{x:+.2f}" for x in m.max(dim=1).values))
            sigma *= ratio
        # independent test of each chain, and of reflexes alone
        T = self.test
        cand = mean
        m = self._score(make, cand[:, None, :].repeat(1, T, 1).view(C * T, D),
                        C * T, 7).view(C, T).cpu()
        base = self._score(make, None, T, 7).cpu()
        stat = lambda x: (float(x.mean()), float(x.std()),
                          float((x > 0).float().mean()))
        scores = [stat(m[c]) for c in range(C)]
        b = stat(base)
        key = lambda s: s[0] - self.risk * s[1]
        best = max(range(C), key=lambda c: key(scores[c]))
        # The best of several chains looks better than it is. It is
        # played again on fresh noise next to reflexes alone and is
        # used only if it is ahead by `min_gain` and by more than the
        # noise of that comparison.
        m2 = self._score(make, cand[best][None].repeat(T, 1), T, 99).cpu()
        b2 = self._score(make, None, T, 99).cpu()
        gain = float(m2.mean() - b2.mean())
        se = float((m2.var() / T + b2.var() / T).sqrt())
        use_plan = gain > max(self.min_gain, 2.0 * se)
        scores[best] = stat(m2)
        b = stat(b2)
        return dict(plan=cand[best] if use_plan else None, gain=gain,
                    margin=scores[best][0], sd=scores[best][1],
                    p_ahead=scores[best][2], reflex_margin=b[0],
                    reflex_sd=b[1], reflex_p_ahead=b[2], use_plan=use_plan,
                    chains=[round(s[0], 3) for s in scores],
                    seconds=_time.time() - t0,
                    text=self.describe(cand[best]))


# ── the playbook: a short menu instead of free-form plans ─────────────
#
# The free-form planner above found, in the arena, that the plans worth
# having are a handful of plain manoeuvres, that it over-rates its own
# plans by about 0.3 of margin, and that it takes 5-9 s. The playbook
# asks the simulator one cheaper question at contact: "fight now, or do
# one of these first?" Every play and plain fighting are played on the
# SAME copies of the position (paired, so the comparison is not blurred
# by which copy got lucky), in one batch.
#
# First test in the game (arena tag `plays`, Nov 28 2026: 4 fights x
# 6 controls x 4 runs): no play beat fighting on by more than 0.08 of
# margin, gathering against Banelings cost 0.6-0.7, and the simulator's
# expected gain per play did not track the real one (correlation -0.2
# over 16 fight x play pairs; it expected +0.35 from gathering against
# Banelings). Chosen by simulator, the playbook came out level with the
# controller alone (+0.07, -0.04, +0.09, +0.06). So: not for games yet.
# `python mining/plays_calib.py TAG` is the yardstick - the
# simulator has to rank plays the way the game does before a planner on
# top of it can pay.
#
#   name: (centre moves this far along the line to the enemy by the end,
#          squeeze, leash)   - see fightsim.Sim.set_plan
PLAYS = {
    "gather":      (0.0, 0.3, 2.5),     # close up around the centre
    "gather_back": (-7.0, 0.3, 2.5),    # close up while giving ground
    "fall_back":   (-10.0, 1.0, 2.5),   # give ground in formation
    "hold":        (0.0, 1.0, 3.0),     # stand; do not chase
}


class Playbook:
    def __init__(self, horizon: float = 6.0, K: int = 3, test: int = 32,
                 tail: float = 40.0, min_gain: float = 0.10,
                 plays: Optional[List[str]] = None):
        self.H, self.K, self.T, self.tail = horizon, K, test, tail
        self.min_gain = min_gain
        self.names = list(plays or PLAYS)

    def arrays(self, name: str, axis):
        """One play as (wp (G,K,2), leash (G,), squeeze (G,)) for the
        line `axis` (unit vector from our centre to theirs)."""
        fwd, sq, leash = PLAYS[name]
        ax = torch.as_tensor(axis, dtype=torch.float32).view(1, 1, 2)
        frac = torch.arange(1, self.K + 1, dtype=torch.float32) / self.K
        wp = (fwd * frac).view(1, self.K, 1) * ax          # (1, K, 2)
        return (wp.repeat(G, 1, 1), torch.full((G,), float(leash)),
                torch.full((G,), float(sq)))

    def choose(self, make: Callable[[int, int], Sim], seed: int = 0) -> Dict:
        """make(B, seed) -> a Sim holding B copies of the position now.
        Returns the play to make (None = fight now) and what the
        simulator expects of each."""
        t0 = _time.time()
        T, P = self.T, len(self.names) + 1
        sim = make(P * T, seed)
        # block p of T copies plays option p; the blocks start identical
        for k in ("pos", "cd"):
            x = getattr(sim, k)
            setattr(sim, k, x[:T].repeat(P, *([1] * (x.dim() - 1))).clone())
        sim.mark()
        us = (sim.alive & (sim.side == 0)[None] & (sim.grp >= 0)[None])
        them = (sim.alive & (sim.side == 1)[None])
        cu = (sim.pos * us[:, :, None]).sum(1) / us.sum(1, keepdim=True).clamp(min=1)
        ct = (sim.pos * them[:, :, None]).sum(1) / them.sum(1, keepdim=True).clamp(min=1)
        ax = (ct - cu)
        ax = (ax / ax.norm(dim=1, keepdim=True).clamp(min=1e-3)).cpu()
        wp = torch.zeros(P * T, G, self.K, 2)
        leash = torch.full((P * T, G), 15.0)
        sq = torch.ones(P * T, G)
        on = torch.zeros(P * T, dtype=torch.bool)
        for p, name in enumerate(self.names, start=1):
            fwd, s_, l_ = PLAYS[name]
            frac = torch.arange(1, self.K + 1, dtype=torch.float32) / self.K
            blk = slice(p * T, (p + 1) * T)
            wp[blk] = (fwd * frac).view(1, 1, self.K, 1) * ax[blk].view(T, 1, 1, 2)
            leash[blk], sq[blk], on[blk] = l_, s_, True
        sim.set_plan(wp, leash, self.H, on, sq)
        sim.advance(self.H)
        sim.plan = None
        for k in range(int(self.tail / sim.dt)):
            sim.step()
            if k % 8 == 7 and bool(sim.done.all()):
                break
        m = sim.soft_margin().view(P, T).cpu()
        base = m[0]
        out = {"fight": float(base.mean())}
        best, best_gain, best_se = None, 0.0, 0.0
        for p, name in enumerate(self.names, start=1):
            d = m[p] - base                               # paired
            gain, se = float(d.mean()), float(d.std() / T ** 0.5)
            out[name] = float(m[p].mean())
            if gain > max(self.min_gain, 2.0 * se) and gain > best_gain:
                best, best_gain, best_se = name, gain, se
        return dict(play=best, gain=best_gain, se=best_se, margins=out,
                    axis=[float(ax[0, 0]), float(ax[0, 1])],
                    seconds=_time.time() - t0)


def playbook_demo(names: List[str], R: int = 3) -> None:
    """What the simulator expects of each play at the start of each
    scenario (R different starting positions each)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    PB = Playbook()
    print(f"{'scenario':18s} {'fight':>7s} " + " ".join(
        f"{n:>12s}" for n in PB.names) + "   choice (gain)   seconds")
    for name in names:
        ours, theirs, posture, upt, _ = SCENARIOS[name]
        for r in range(R):
            w = Sim(ours, theirs, posture=posture, up_us=1, up_them=upt,
                    ctrl_us="machine", B=1, device=dev, seed=10 + r)
            # walk in to contact first, the way the arena does
            for _ in range(400):
                us = w.alive[0] & (w.side == 0) & w.fighter
                th = w.alive[0] & (w.side == 1)
                ct = w.pos[0][th].mean(0)
                if float((w.pos[0][us] - ct).norm(dim=1).min()) < 16.0:
                    break
                w.step()
            res = PB.choose(lambda B, seed: w.fork(0, B, jitter=0.15,
                                                    seed=seed), seed=r)
            mg = res["margins"]
            print(f"{name:18s} {mg['fight']:+7.2f} " + " ".join(
                f"{mg[n]:+12.2f}" for n in PB.names)
                + f"   {res['play'] or 'fight'} ({res['gain']:+.2f})"
                + f"   {res['seconds']:.2f}")


# ── does planning beat reflexes, in the simulator? ────────────────────

SCENARIOS = {
    # name: (ours, theirs, posture, up_them, what it is about)
    "sieged_line": ({"MARINE": 40, "SIEGETANK": 7, "VIKINGFIGHTER": 4,
                     "MEDIVAC": 2},
                    {"MARINE": 16, "MARAUDER": 10, "SIEGETANKSIEGED": 4,
                     "HELLION": 3, "MEDIVAC": 2, "VIKINGFIGHTER": 2},
                    "we_attack", 0, "attacking a sieged Terran line"),
    "strung_out": ({"MARINE": 40, "SIEGETANK": 4, "MEDIVAC": 4},
                   {"ROACH": 15, "BANELING": 11, "ZERGLING": 10,
                    "HYDRALISK": 7},
                   "column", 1, "caught strung out by fast Zerg"),
    "ling_bane": ({"MARINE": 45, "MEDIVAC": 4},
                  {"ZERGLING": 60, "BANELING": 20},
                  "meet", 1, "Marines against Zerglings and Banelings"),
    "outnumbered": ({"MARINE": 20, "MARAUDER": 6, "MEDIVAC": 2},
                    {"ROACH": 24, "HYDRALISK": 14, "ZERGLING": 16},
                    "meet", 1, "half their value: should we fight at all"),
    "tanks_defend": ({"MARINE": 24, "MARAUDER": 6, "SIEGETANK": 5,
                      "MEDIVAC": 3},
                     {"ROACH": 22, "HYDRALISK": 12, "ZERGLING": 20,
                      "BANELING": 8},
                     "meet", 1, "tank group met in the open by more Zerg"),
    "even_roach_hydra": ({"MARINE": 30, "MARAUDER": 10, "MEDIVAC": 6},
                         {"ROACH": 22, "HYDRALISK": 12},
                         "meet", 1, "an even fight"),
}


def closed_loop(name: str, replan_s: float = 3.0, R: int = 6,
                planner: Optional[Planner] = None, verbose: bool = False
                ) -> Dict:
    """Play scenario `name` R times in the simulator three ways: reflexes
    only; one plan made at the start; re-planning every `replan_s`."""
    ours, theirs, posture, upt, _ = SCENARIOS[name]
    P = planner or Planner()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def world(seed):
        return Sim(ours, theirs, posture=posture, up_us=1, up_them=upt,
                   ctrl_us="machine", B=R, device=dev, seed=seed)

    out = {}
    w = world(1)
    r = w.run(90.0)
    out["reflex"] = (float(r["margin"].mean()),
                     float((r["win"] == 1).float().mean()))
    for mode in ("plan once", "replan"):
        w = world(1)
        t_plan = 0.0
        texts = []
        last = [None] * R
        t = 0.0
        while t < 90.0 and not bool(w.done.all()):
            if mode == "replan" or t == 0.0:
                wp = torch.zeros(R, G, P.K, 2)
                leash = torch.full((R, G), 15.0)
                on = torch.zeros(R, dtype=torch.bool)
                any_plan = False
                for b in range(R):
                    if bool(w.done[b]):
                        continue
                    res = P.plan(lambda B, seed, b=b: w.fork(
                        b, B, jitter=0.15, seed=seed), warm=last[b],
                        verbose=verbose and b == 0 and t == 0.0)
                    t_plan += res["seconds"]
                    if res["use_plan"]:
                        a, l = P.decode(res["plan"].view(1, -1))
                        wp[b], leash[b] = a[0], l[0]
                        last[b] = res["plan"]
                        on[b] = True
                        any_plan = True
                        if b == 0:
                            texts.append(f"t={t:.0f}s {res['text']} "
                                         f"(sim margin {res['margin']:+.2f} "
                                         f"vs reflex {res['reflex_margin']:+.2f})")
                    else:
                        last[b] = None
                        if b == 0:
                            texts.append(f"t={t:.0f}s reflexes "
                                         f"(no plan beat {res['reflex_margin']:+.2f})")
                if any_plan:
                    w.set_plan(wp, leash, P.H, on)
                else:
                    w.plan = None
            w.advance(replan_s if mode == "replan" else P.H)
            t += replan_s if mode == "replan" else P.H
            if mode == "plan once":
                w.plan = None
                r = w.run(90.0 - t)
                break
        v = [(w.value[None] * w.alive * (w.side == s)[None]).sum(dim=1)
             for s in (0, 1)]
        margin = ((w.v0[1] - v[1]) - (w.v0[0] - v[0])) / max(1.0, w.v0[0])
        fa = [(w.alive & (w.side == s)[None] & w.fighter[None]).any(dim=1)
              for s in (0, 1)]
        out[mode] = (float(margin.mean()),
                     float((fa[0] & ~fa[1]).float().mean()))
        out[mode + " seconds"] = t_plan
        out[mode + " text"] = texts
    return out


def demo(names: List[str]) -> None:
    print(f"{'scenario':18s} {'reflexes':>16s} {'one plan':>16s} "
          f"{'re-planning':>16s}   planning time")
    for name in names:
        r = closed_loop(name)
        print(f"{name:18s} "
              + " ".join(f"{r[k][0]:+7.2f} ({r[k][1]:4.0%})"
                         for k in ("reflex", "plan once", "replan"))
              + f"   {r['replan seconds']:.0f} s   - {SCENARIOS[name][4]}")
        for line in r["replan text"][:4]:
            print(f"      {line}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "plays":
        playbook_demo(a[1:] if len(a) > 1 else list(SCENARIOS))
    elif a and a[0] == "one":
        r = closed_loop(a[1], verbose=True)
        for k, v in r.items():
            print(k, v)
    else:
        demo(a[1:] if len(a) > 1 else list(SCENARIOS))
