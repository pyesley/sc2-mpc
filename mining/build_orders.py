"""
Four stock Terran build orders for the heuristic scenario-mining bot.

Each build order is a class with one async `step(bot)` entrypoint that
the bot calls every game step. The base class handles the universals
(SCV training, supply depot triggers, depot lowering, MULEs, OC
upgrade); subclasses add tech-tree progression and unit production.

Build orders are intentionally simple — they are scaffolding to
generate combat scenarios, not to win against good AI. Wins/losses
against Computer at various difficulties are how we surface engagements
worth turning into SMPC scenarios.
"""

from __future__ import annotations

from typing import Set

from sc2.bot_ai import BotAI
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.units import Units


# ─── Base class ──────────────────────────────────────────────

class BuildOrder:
    name: str = "base"
    # Unit types that count as "army" — used by attack logic and by
    # the engagement logger to filter our combat units.
    army_types: Set[UnitTypeId] = set()
    # Min army supply before launching the first attack.
    attack_army_supply: int = 30
    # Soft cap on workers across all bases.
    worker_cap: int = 22

    async def step(self, bot: BotAI):
        await self._workers(bot)
        await self._supply(bot)
        await self._lower_depots(bot)
        await self._orbital(bot)
        await self._production(bot)

    # --- universals ---------------------------------------------------

    async def _workers(self, bot: BotAI):
        if not bot.townhalls.exists:
            return
        if bot.workers.amount < min(self.worker_cap,
                                    16 * bot.townhalls.amount):
            for th in bot.townhalls.ready.idle:
                if bot.can_afford(UnitTypeId.SCV) and bot.supply_left >= 1:
                    th.train(UnitTypeId.SCV)
        # distribute_workers is rebalance-only and cheap when balanced.
        await bot.distribute_workers()

    async def _supply(self, bot: BotAI):
        # Trigger when low; but don't spam pending depots. supply_used
        # gate avoids the early-game supply-block rule firing before we
        # have minerals to spend.
        if (bot.supply_used >= 13
                and bot.supply_left < 4
                and bot.already_pending(UnitTypeId.SUPPLYDEPOT) == 0
                and bot.can_afford(UnitTypeId.SUPPLYDEPOT)
                and bot.supply_cap < 200):
            pos = bot.start_location.towards(bot.game_info.map_center, 6)
            await bot.build(UnitTypeId.SUPPLYDEPOT, near=pos)

    async def _lower_depots(self, bot: BotAI):
        for d in bot.structures(UnitTypeId.SUPPLYDEPOT).ready:
            d(AbilityId.MORPH_SUPPLYDEPOT_LOWER)

    async def _orbital(self, bot: BotAI):
        # Don't filter on .idle — a CC mid-training-an-SCV is the
        # common case and the upgrade ability still resolves correctly.
        for cc in bot.townhalls(UnitTypeId.COMMANDCENTER).ready:
            if (bot.structures(UnitTypeId.BARRACKS).ready.exists
                    and bot.can_afford(UnitTypeId.ORBITALCOMMAND)
                    and cc.is_idle):
                cc(AbilityId.UPGRADETOORBITAL_ORBITALCOMMAND)
        for oc in bot.townhalls(UnitTypeId.ORBITALCOMMAND).ready:
            if oc.energy >= 50 and bot.mineral_field.exists and bot.townhalls.exists:
                mf = bot.mineral_field.closest_to(oc)
                oc(AbilityId.CALLDOWNMULE_CALLDOWNMULE, mf)

    async def _build_refinery(self, bot: BotAI, max_gases: int):
        if bot.gas_buildings.amount >= max_gases:
            return
        if bot.already_pending(UnitTypeId.REFINERY) > 0:
            return
        if not bot.can_afford(UnitTypeId.REFINERY):
            return
        for cc in bot.townhalls.ready:
            for vg in bot.vespene_geyser.closer_than(15.0, cc):
                if not bot.gas_buildings.closer_than(1.0, vg):
                    await bot.build(UnitTypeId.REFINERY, vg)
                    return

    async def _build_n(self, bot: BotAI, what: UnitTypeId, target: int,
                       near: Point2 = None):
        existing = (bot.structures(what).amount + bot.already_pending(what))
        if existing >= target:
            return
        if not bot.can_afford(what):
            return
        if near is None:
            near = bot.start_location.towards(bot.game_info.map_center, 6)
        await bot.build(what, near=near)

    # --- subclass hook ------------------------------------------------

    async def _production(self, bot: BotAI):
        raise NotImplementedError

    def army_units(self, bot: BotAI) -> Units:
        return bot.units.filter(lambda u: u.type_id in self.army_types)

    # Units excluded from the main attack force and dispatched as
    # solo harass missions instead. Default = none. bio_with_air
    # overrides this to return banshees.
    harass_types: Set[UnitTypeId] = set()

    def harass_units(self, bot: BotAI) -> Units:
        return bot.units.filter(lambda u: u.type_id in self.harass_types)


# ─── Build #1: Bio (Marine + Marauder) ──────────────────────

class BioMarineMarauder(BuildOrder):
    name = "bio_marine_marauder"
    army_types = {UnitTypeId.MARINE, UnitTypeId.MARAUDER}
    attack_army_supply = 24

    async def _production(self, bot: BotAI):
        b = lambda t: bot.structures(t)

        # Barracks: 2 total. First when supply ≥ 16, second after gas.
        if bot.supply_used >= 15:
            await self._build_n(bot, UnitTypeId.BARRACKS, 1)
        if bot.supply_used >= 19 and b(UnitTypeId.REFINERY).ready.exists:
            await self._build_n(bot, UnitTypeId.BARRACKS, 2)

        # Gas: 1 after first rax, 2 after second.
        if b(UnitTypeId.BARRACKS).ready.exists:
            await self._build_refinery(bot, max_gases=1)
        if b(UnitTypeId.BARRACKS).amount >= 2:
            await self._build_refinery(bot, max_gases=2)

        # Tech Lab on first idle barracks; Reactor on the second.
        ready_rax = b(UnitTypeId.BARRACKS).ready
        rax_no_addon = ready_rax.filter(lambda r: r.add_on_tag == 0)
        for i, rax in enumerate(rax_no_addon):
            if i == 0 and bot.can_afford(UnitTypeId.BARRACKSTECHLAB):
                rax.build(UnitTypeId.BARRACKSTECHLAB)
            elif i == 1 and bot.can_afford(UnitTypeId.BARRACKSREACTOR):
                rax.build(UnitTypeId.BARRACKSREACTOR)

        # Stim research as soon as a tech lab is ready.
        for tl in b(UnitTypeId.BARRACKSTECHLAB).ready.idle:
            if (UpgradeId.STIMPACK not in bot.state.upgrades
                    and bot.can_afford(UpgradeId.STIMPACK)):
                tl.research(UpgradeId.STIMPACK)

        # Train: marauder from tech-lab rax, marines from reactor rax.
        for rax in ready_rax.idle:
            if rax.has_techlab:
                if (bot.can_afford(UnitTypeId.MARAUDER)
                        and bot.supply_left >= 2):
                    rax.train(UnitTypeId.MARAUDER)
            else:
                if (bot.can_afford(UnitTypeId.MARINE)
                        and bot.supply_left >= 1):
                    rax.train(UnitTypeId.MARINE)


# ─── Build #2: Mech (Tank + Marine) ─────────────────────────

class MechTankMarine(BuildOrder):
    name = "mech_tank_marine"
    army_types = {UnitTypeId.MARINE, UnitTypeId.SIEGETANK,
                  UnitTypeId.SIEGETANKSIEGED}
    attack_army_supply = 30

    async def _production(self, bot: BotAI):
        b = lambda t: bot.structures(t)

        if bot.supply_used >= 15:
            await self._build_n(bot, UnitTypeId.BARRACKS, 1)
        if b(UnitTypeId.BARRACKS).ready.exists:
            await self._build_refinery(bot, max_gases=1)
            await self._build_n(bot, UnitTypeId.FACTORY, 1)
        if b(UnitTypeId.FACTORY).ready.exists:
            await self._build_refinery(bot, max_gases=2)
            await self._build_n(bot, UnitTypeId.FACTORY, 2)

        # Tech lab on factory #1 → tanks; reactor on factory #2 (if any).
        for i, fac in enumerate(b(UnitTypeId.FACTORY).ready.filter(
                lambda u: u.add_on_tag == 0)):
            if i == 0 and bot.can_afford(UnitTypeId.FACTORYTECHLAB):
                fac.build(UnitTypeId.FACTORYTECHLAB)

        # Marines from barracks.
        for rax in b(UnitTypeId.BARRACKS).ready.idle:
            if bot.can_afford(UnitTypeId.MARINE) and bot.supply_left >= 1:
                rax.train(UnitTypeId.MARINE)

        # Tanks from factory + tech lab; nothing useful from a bare
        # factory in this build, so leave it idle if no tech lab yet.
        for fac in b(UnitTypeId.FACTORY).ready.idle:
            if fac.has_techlab and bot.can_afford(UnitTypeId.SIEGETANK) and bot.supply_left >= 3:
                fac.train(UnitTypeId.SIEGETANK)


# ─── Build #3: Marine + Medivac (Drop) ──────────────────────

class MarineMedivacDrop(BuildOrder):
    name = "marine_medivac_drop"
    army_types = {UnitTypeId.MARINE, UnitTypeId.MARAUDER, UnitTypeId.MEDIVAC}
    attack_army_supply = 28

    async def _production(self, bot: BotAI):
        b = lambda t: bot.structures(t)

        if bot.supply_used >= 15:
            await self._build_n(bot, UnitTypeId.BARRACKS, 1)
        if b(UnitTypeId.BARRACKS).ready.exists:
            await self._build_refinery(bot, max_gases=1)
            await self._build_n(bot, UnitTypeId.BARRACKS, 2)
        if b(UnitTypeId.BARRACKS).amount >= 2:
            await self._build_refinery(bot, max_gases=2)
            await self._build_n(bot, UnitTypeId.FACTORY, 1)
        if b(UnitTypeId.FACTORY).ready.exists:
            await self._build_n(bot, UnitTypeId.STARPORT, 1)

        # Reactor on first rax (mass marines), tech lab on second.
        ready_rax = b(UnitTypeId.BARRACKS).ready
        rax_no_addon = ready_rax.filter(lambda r: r.add_on_tag == 0)
        for i, rax in enumerate(rax_no_addon):
            if i == 0 and bot.can_afford(UnitTypeId.BARRACKSREACTOR):
                rax.build(UnitTypeId.BARRACKSREACTOR)
            elif i == 1 and bot.can_afford(UnitTypeId.BARRACKSTECHLAB):
                rax.build(UnitTypeId.BARRACKSTECHLAB)

        # Reactor on starport for paired medivacs.
        for sp in b(UnitTypeId.STARPORT).ready.filter(lambda u: u.add_on_tag == 0):
            if bot.can_afford(UnitTypeId.STARPORTREACTOR):
                sp.build(UnitTypeId.STARPORTREACTOR)

        # Stim
        for tl in b(UnitTypeId.BARRACKSTECHLAB).ready.idle:
            if (UpgradeId.STIMPACK not in bot.state.upgrades
                    and bot.can_afford(UpgradeId.STIMPACK)):
                tl.research(UpgradeId.STIMPACK)

        # Train: marines from any rax, marauders from tech-lab rax,
        # medivacs from starport.
        for rax in ready_rax.idle:
            if rax.has_techlab and bot.can_afford(UnitTypeId.MARAUDER) and bot.supply_left >= 2:
                rax.train(UnitTypeId.MARAUDER)
            elif bot.can_afford(UnitTypeId.MARINE) and bot.supply_left >= 1:
                rax.train(UnitTypeId.MARINE)

        for sp in b(UnitTypeId.STARPORT).ready.idle:
            if bot.can_afford(UnitTypeId.MEDIVAC) and bot.supply_left >= 2:
                sp.train(UnitTypeId.MEDIVAC)


# ─── Build #4: Mass Marine (4-rax all-in) ───────────────────

class MassMarine(BuildOrder):
    name = "mass_marine"
    army_types = {UnitTypeId.MARINE}
    attack_army_supply = 26
    worker_cap = 18  # all-in → minimal worker count

    async def _production(self, bot: BotAI):
        # No gas; pump marines from 4 barracks.
        for target_count in (1, 2, 3, 4):
            need_supply = 14 + 2 * target_count
            if bot.supply_used >= need_supply:
                await self._build_n(bot, UnitTypeId.BARRACKS, target_count)

        for rax in bot.structures(UnitTypeId.BARRACKS).ready.idle:
            if bot.can_afford(UnitTypeId.MARINE) and bot.supply_left >= 1:
                rax.train(UnitTypeId.MARINE)


# ─── Build #5: Bio + Air (Vikings + Banshees) ───────────────

class BioWithAir(BuildOrder):
    """Bio core (rax + factory) plus 2 starports for air. Vikings fold
    into the main army; banshees are harass-mission units sent solo
    at the enemy main."""
    name = "bio_with_air"
    army_types = {UnitTypeId.MARINE, UnitTypeId.MARAUDER,
                  UnitTypeId.MEDIVAC, UnitTypeId.VIKING,
                  UnitTypeId.VIKINGFIGHTER, UnitTypeId.VIKINGASSAULT}
    harass_types = {UnitTypeId.BANSHEE}
    attack_army_supply = 26

    async def _production(self, bot: BotAI):
        b = lambda t: bot.structures(t)

        if bot.supply_used >= 15:
            await self._build_n(bot, UnitTypeId.BARRACKS, 1)
        if b(UnitTypeId.BARRACKS).ready.exists:
            await self._build_refinery(bot, max_gases=1)
            await self._build_n(bot, UnitTypeId.BARRACKS, 2)
        if b(UnitTypeId.BARRACKS).amount >= 2:
            await self._build_refinery(bot, max_gases=2)
            await self._build_n(bot, UnitTypeId.FACTORY, 1)
        if b(UnitTypeId.FACTORY).ready.exists:
            await self._build_n(bot, UnitTypeId.STARPORT, 2)

        # Tech lab on rax #1 (marauders + stim), reactor on rax #2.
        ready_rax = b(UnitTypeId.BARRACKS).ready
        rax_no_addon = ready_rax.filter(lambda r: r.add_on_tag == 0)
        for i, rax in enumerate(rax_no_addon):
            if i == 0 and bot.can_afford(UnitTypeId.BARRACKSTECHLAB):
                rax.build(UnitTypeId.BARRACKSTECHLAB)
            elif i == 1 and bot.can_afford(UnitTypeId.BARRACKSREACTOR):
                rax.build(UnitTypeId.BARRACKSREACTOR)

        # Reactor on starport #1 (medivacs/vikings paired), tech lab on #2 (banshees).
        ready_sp_no_addon = b(UnitTypeId.STARPORT).ready.filter(
            lambda u: u.add_on_tag == 0)
        for i, sp in enumerate(ready_sp_no_addon):
            if i == 0 and bot.can_afford(UnitTypeId.STARPORTREACTOR):
                sp.build(UnitTypeId.STARPORTREACTOR)
            elif i == 1 and bot.can_afford(UnitTypeId.STARPORTTECHLAB):
                sp.build(UnitTypeId.STARPORTTECHLAB)

        # Stim
        for tl in b(UnitTypeId.BARRACKSTECHLAB).ready.idle:
            if (UpgradeId.STIMPACK not in bot.state.upgrades
                    and bot.can_afford(UpgradeId.STIMPACK)):
                tl.research(UpgradeId.STIMPACK)

        # Bio production
        for rax in ready_rax.idle:
            if rax.has_techlab and bot.can_afford(UnitTypeId.MARAUDER) and bot.supply_left >= 2:
                rax.train(UnitTypeId.MARAUDER)
            elif bot.can_afford(UnitTypeId.MARINE) and bot.supply_left >= 1:
                rax.train(UnitTypeId.MARINE)

        # Air production
        n_medivac = bot.units(UnitTypeId.MEDIVAC).amount
        n_viking = (bot.units(UnitTypeId.VIKINGFIGHTER).amount
                    + bot.units(UnitTypeId.VIKINGASSAULT).amount)
        n_banshee = bot.units(UnitTypeId.BANSHEE).amount

        for sp in b(UnitTypeId.STARPORT).ready.idle:
            if sp.has_reactor:
                # Reactor SP: alternate medivac and viking; cap each at 2.
                if n_medivac < 2 and bot.can_afford(UnitTypeId.MEDIVAC) and bot.supply_left >= 2:
                    sp.train(UnitTypeId.MEDIVAC)
                elif n_viking < 4 and bot.can_afford(UnitTypeId.VIKINGFIGHTER) and bot.supply_left >= 2:
                    sp.train(UnitTypeId.VIKINGFIGHTER)
            elif sp.has_techlab:
                # Tech-lab SP: banshees for harass; cap at 2 so we keep
                # gas for the rest of the army.
                if n_banshee < 2 and bot.can_afford(UnitTypeId.BANSHEE) and bot.supply_left >= 3:
                    sp.train(UnitTypeId.BANSHEE)


# ─── Registry ───────────────────────────────────────────────

BUILD_ORDERS = {
    "bio_marine_marauder": BioMarineMarauder,
    "mech_tank_marine":    MechTankMarine,
    "marine_medivac_drop": MarineMedivacDrop,
    "mass_marine":         MassMarine,
    "bio_with_air":        BioWithAir,
}


def get_build_order(name: str) -> BuildOrder:
    if name not in BUILD_ORDERS:
        raise ValueError(
            f"Unknown build order {name!r}. Available: {sorted(BUILD_ORDERS)}")
    return BUILD_ORDERS[name]()
