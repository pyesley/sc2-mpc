"""enemy_live — runs mining.enemy_model inside a game.

Every 10 s it hands the model what the bot saw (enemy army units by tag,
our kills, the highest counts seen) and logs it:

    kind: enemy_seen   t, u [[tag, type]..] seen in the last 10 s, k [[tag, type]..] killed
    kind: enemy_est    t, army (model), bot (most ever seen, valued), prior

so `python -m mining.enemy_model build RUN` can replay exactly what the
live model was fed, and `fit` can learn from it.

  W_ENEMY_MODEL_LOG=0   switch the whole thing off (default 1: it runs
                        and logs in every game but decides nothing)
  W_ENEMY_MODEL=1       the attack gate judges our army against the
                        model's enemy army instead of the highest counts
                        ever seen (off by default)
  W_EM_ATTACK_RATIO     strength ratio needed to attack when the model
                        is used (1.2; the old 2.0 was set for an enemy
                        estimate that ran at about half the truth)

Needs mining/enemy_model_fit.pkl (python -m mining.enemy_model fit) and
a prior for the opponent level (OPPONENT_DIFF); otherwise it stays off.
"""

from __future__ import annotations

import os
import pickle
from typing import List, Optional

from . import gamerec_data as D
from . import enemy_model as EM

BIN = 10.0
_BUNDLE = None


def _bundle():
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = pickle.load(open(EM.FitCorrection.PATH, "rb"))
        _BUNDLE["priors"] = {k: EM.Prior.from_dict(d) for k, d in (_BUNDLE.get("priors") or {}).items()}
    return _BUNDLE


class LiveEnemy:
    def __init__(self):
        self.ok = False
        self.model: Optional[EM.EnemyModel] = None
        self.race = "*"
        self.level = os.environ.get("OPPONENT_DIFF", "")
        self.types = {}            # tag -> type, every enemy unit ever seen
        self.bin = {}              # army tags seen since the last flush
        self.kbin = []             # [tag, type] killed since the last flush
        self.dead = set()
        self.t_flush = 0.0
        self._cache = (-1e9, None)
        if os.environ.get("W_ENEMY_MODEL_LOG", "1") != "1":
            return
        try:
            b = _bundle()
            pri = EM.pick_prior(b["priors"] or {}, self.level, "*")
            if pri is None:
                return
            self.model = EM.EnemyModel(pri)
            self.model.fit = EM.FitCorrection.load(self.level, "*", bundle=b)
            self.ok = True
        except Exception as e:
            print(f"[ENEMY_MODEL] off: {type(e).__name__}: {e}")

    def use(self) -> bool:
        return self.ok and os.environ.get("W_ENEMY_MODEL", "0") == "1"

    def step(self, bot) -> None:
        if not self.ok:
            return
        t = float(bot.time)
        for u in bot.enemy_units:
            name = D.norm(u.type_id.name)
            self.types[u.tag] = name
            if D.cat(name) == "A":
                self.bin[u.tag] = name
        for tag in (getattr(bot.state, "dead_units", None) or ()):
            ty = self.types.get(tag)
            if ty is not None and tag not in self.dead:
                self.dead.add(tag)
                if D.cat(ty) == "A":
                    self.kbin.append([tag, ty])
        if t - self.t_flush < BIN:
            return
        self.t_flush = t
        m = self.model
        if self.race == "*":
            r = bot.observation_log.enemy_race_inferred()
            if r in ("T", "P", "Z"):
                self.race = r
                pri = EM.pick_prior(_bundle()["priors"], self.level, r)
                if pri is not None:
                    m.p = pri
                m.fit.race = r
        for tag, ty in self.kbin:
            m.observe_kill(t, tag, ty)
        seen = sorted(self.bin.items())
        if seen:
            m.observe_units(t, seen)
        # the same "highest count per type, top six" the snapshot logs
        counts = {ty: o.max_count_seen for ty, o in bot.observation_log.units.items()
                  if o.max_count_seen > 0}
        top = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:6])
        m.observe_max(t, {D.norm(k): v for k, v in top.items()})
        gl = getattr(bot, "game_log", None)
        if gl is not None:
            if seen or self.kbin:
                gl._write({"kind": "enemy_seen", "t": round(t, 1),
                           "u": [[a, b] for a, b in seen], "k": self.kbin})
            if int(t // BIN) % 3 == 0:
                gl._write({"kind": "enemy_est", "t": round(t, 1),
                           "army": round(self.army(t)), "bot": round(EM.bot_belief(m)),
                           "prior": round(m.p.at(m.p.army, t)), "race": self.race})
        self.bin, self.kbin = {}, []

    def estimate(self, t: float) -> dict:
        if t - self._cache[0] > 2.0:
            self._cache = (t, self.model.estimate(t))
        return self._cache[1]

    def army(self, t: float) -> float:
        return float(self.estimate(t)["army"])

    def enemy_flat(self, t: float) -> List[str]:
        """The estimated enemy army as a list of unit names, for
        micro_eval.evaluate."""
        out: List[str] = []
        for ty, v in self.estimate(t)["comp_value"].items():
            val = D.value(ty)
            if val > 0:
                out += [ty] * int(v / val + 0.5)
        return out
