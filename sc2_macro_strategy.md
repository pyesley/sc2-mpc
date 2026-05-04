# SC2 Macro Strategy Neural Network — Implementation Specification

## Overview

This document specifies a **macro-level strategy network** for a StarCraft II bot. The macro network handles all economic, production, tech, and strategic timing decisions. A separate **Stochastic MPC (SMPC) micro controller** handles unit-level combat (not covered here). The two systems communicate through a clean interface defined in this document.

The architecture follows the AlphaStar paper (Vinyals et al., Nature 2019), adapted and simplified for macro-only control on constrained hardware (RTX 4080 laptop for runtime, RTX 3090 desktop for training).

---

## 1. System Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                   Game Loop (PySC2)                      │
│                                                         │
│  raw_obs ──► MacroAgent.step(obs) ──► sc2_actions       │
│                     │                                    │
│          ┌──────────┴──────────┐                        │
│          │   MacroNetwork      │                        │
│          │                     │                        │
│          │  ┌───────────────┐  │                        │
│          │  │ Entity Encoder│  │                        │
│          │  │ (Transformer) │──┤                        │
│          │  └───────────────┘  │                        │
│          │  ┌───────────────┐  │                        │
│          │  │Spatial Encoder│  │                        │
│          │  │  (CNN + Res)  │──┤                        │
│          │  └───────────────┘  │  ┌──────────────────┐  │
│          │  ┌───────────────┐  ├──│   Core (LSTM)    │  │
│          │  │Scalar Encoder │  │  └────────┬─────────┘  │
│          │  │  (MLP + Emb)  │──┤           │            │
│          │  └───────────────┘  │  ┌────────▼─────────┐  │
│          │                     │  │  Action Heads     │  │
│          │                     │  │  (Auto-regressive)│  │
│          │                     │  └────────┬─────────┘  │
│          └─────────────────────┘           │            │
│                                            │            │
│              ┌─────────────────────────────┘            │
│              ▼                                          │
│     MacroDecision(action_type, args)                    │
│              │                                          │
│              ▼                                          │
│     ActionTranslator ──► PySC2 FunctionCall             │
│                                                         │
│  [When engagement detected] ──► SMPC Micro Controller   │
└─────────────────────────────────────────────────────────┘
```

---

## 2. Dependencies and Environment

```python
# requirements.txt
torch>=2.0
pysc2>=4.0          # Blizzard's SC2 Python API
s2clientprotocol    # protobuf definitions for SC2 API
numpy
absl-py             # for SC2 environment flags
wandb               # optional, for training logging
```

**Hardware targets:**
- **Runtime (inference):** RTX 4080 laptop, Linux, headless SC2. Model must run < 10ms per step.
- **Training:** RTX 3090 desktop, Windows. Replay parsing + supervised training.
- **Parallel sims:** 22-core CPU on the laptop for self-play rollout collection.

---

## 3. Game State Representation

### 3.1 Entity Features

Each visible unit (friendly + enemy + neutral) is represented as a feature vector. The entity list is **variable length** — pad to `MAX_ENTITIES = 512` with zero vectors and use a mask.

```python
# entity_features.py

# Per-entity feature vector (total: ~115 floats after encoding)
ENTITY_FEATURES = {
    # Categorical (one-hot or learned embedding)
    "unit_type":           {"type": "categorical", "num_classes": 256, "embed_dim": 32},
    "alliance":            {"type": "categorical", "num_classes": 4, "embed_dim": 4},
        # 0=self, 1=ally, 2=enemy, 3=neutral
    "current_order":       {"type": "categorical", "num_classes": 64, "embed_dim": 16},

    # Continuous (normalized to [0, 1])
    "health_ratio":        {"type": "continuous"},  # health / max_health
    "shield_ratio":        {"type": "continuous"},  # shields / max_shields
    "energy_ratio":        {"type": "continuous"},  # energy / max_energy
    "build_progress":      {"type": "continuous"},  # 0.0 to 1.0
    "weapon_cooldown":     {"type": "continuous"},  # normalized

    # Position (normalized to [0, 1] relative to map dimensions)
    "x":                   {"type": "continuous"},
    "y":                   {"type": "continuous"},

    # Binary flags
    "is_selected":         {"type": "binary"},
    "is_on_screen":        {"type": "binary"},
    "is_cloaked":          {"type": "binary"},
    "is_powered":          {"type": "binary"},
    "is_flying":           {"type": "binary"},
    "is_burrowed":         {"type": "binary"},
    "is_hallucination":    {"type": "binary"},
    "in_cargo":            {"type": "binary"},

    # Additional
    "mineral_cost":        {"type": "continuous"},  # normalized by max unit cost
    "gas_cost":            {"type": "continuous"},
    "food_provided":       {"type": "continuous"},
    "food_required":       {"type": "continuous"},
    "assigned_harvesters": {"type": "continuous"},  # for townhalls/extractors
    "ideal_harvesters":    {"type": "continuous"},
}

def extract_entity_features(obs) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        obs: PySC2 observation object (obs.observation.raw_units)

    Returns:
        entities: Tensor of shape [MAX_ENTITIES, ENTITY_FEATURE_DIM]
        entity_mask: BoolTensor of shape [MAX_ENTITIES], True for real entities
    """
    raw_units = obs.observation.raw_data.units
    entities = []
    for unit in raw_units:
        feat = encode_single_entity(unit)  # -> 1D tensor
        entities.append(feat)

    # Pad or truncate to MAX_ENTITIES
    n = len(entities)
    if n > MAX_ENTITIES:
        entities = entities[:MAX_ENTITIES]
        n = MAX_ENTITIES
    entity_tensor = torch.zeros(MAX_ENTITIES, ENTITY_FEATURE_DIM)
    entity_mask = torch.zeros(MAX_ENTITIES, dtype=torch.bool)
    for i, e in enumerate(entities):
        entity_tensor[i] = e
        entity_mask[i] = True

    return entity_tensor, entity_mask
```

### 3.2 Spatial Features

Encode the minimap as stacked feature planes at **64×64** resolution (smaller than AlphaStar's 128×128 since we only need macro-level spatial info).

```python
# spatial_features.py

SPATIAL_PLANES = {
    "height_map":          1,   # terrain height, normalized
    "visibility":          1,   # 0=unexplored, 0.5=seen, 1.0=visible
    "creep":               1,   # binary
    "player_relative":     4,   # one-hot: self, ally, enemy, neutral
    "unit_density_self":   1,   # count of own units per cell, capped and normalized
    "unit_density_enemy":  1,   # count of enemy units per cell
    "building_density_self": 1,
    "building_density_enemy": 1,
    "resource_density":    1,   # mineral/gas locations
    "pathable":            1,   # can ground units traverse
    "buildable":           1,   # can buildings be placed
}
# Total planes: 14

SPATIAL_RESOLUTION = 64

def extract_spatial_features(obs) -> torch.Tensor:
    """
    Returns:
        spatial: Tensor of shape [NUM_PLANES, 64, 64]
    """
    planes = []

    # From obs.observation.feature_minimap
    minimap = obs.observation.feature_minimap
    planes.append(normalize(minimap.height_map))
    planes.append(encode_visibility(minimap.visibility_map))
    planes.append(minimap.creep.astype(float))
    planes.append(one_hot_2d(minimap.player_relative, num_classes=4))
    # ... etc for each plane

    # Unit density planes: scatter unit positions onto 64x64 grid
    # Group raw_units by alliance, count per cell
    planes.append(compute_density(obs, alliance=SELF))
    planes.append(compute_density(obs, alliance=ENEMY))

    return torch.tensor(np.stack(planes, axis=0), dtype=torch.float32)
```

### 3.3 Scalar Features

Global game state that doesn't have spatial or entity structure.

```python
# scalar_features.py

SCALAR_FEATURES = {
    # Economy (all normalized appropriately)
    "minerals":               "continuous",   # / 5000
    "vespene":                "continuous",   # / 5000
    "mineral_income_rate":    "continuous",   # estimated per-second, / 100
    "vespene_income_rate":    "continuous",   # estimated per-second, / 50
    "food_used":              "continuous",   # / 200
    "food_cap":               "continuous",   # / 200
    "food_army":              "continuous",   # / 200
    "food_workers":           "continuous",   # / 200
    "idle_worker_count":      "continuous",   # / 50
    "warp_gate_count":        "continuous",   # / 20 (protoss-specific, 0 for others)
    "larva_count":            "continuous",   # / 20 (zerg-specific, 0 for others)

    # Game time
    "game_loop":              "continuous",   # / 30000 (normalize to ~1.0 at 20 min)

    # Race matchup (one-hot)
    "player_race":            "categorical_3",  # P, T, Z
    "opponent_race":          "categorical_3",

    # Tech status: binary vector of which upgrades are researched
    "upgrades_researched":    "binary_vector_64",

    # Production: count of each production facility type
    "production_building_counts": "vector_20",

    # Army composition: count of each unit type currently alive (own)
    "own_unit_counts":        "vector_64",  # indexed by unit_type_id mapping

    # Estimated enemy composition from scouting
    "enemy_unit_counts_est":  "vector_64",
    "enemy_last_seen_time":   "vector_64",  # when each enemy type was last scouted

    # Build order so far: first 20 buildings built, as sequence of type IDs
    "build_order_history":    "sequence_20x32",  # embedded below
}

SCALAR_FEATURE_DIM = 0  # computed at init based on above

def extract_scalar_features(obs, game_state_tracker) -> dict[str, torch.Tensor]:
    """
    Args:
        obs: PySC2 observation
        game_state_tracker: our stateful tracker that accumulates info across steps

    Returns:
        Dictionary of scalar feature tensors
    """
    scalars = {}
    player = obs.observation.player
    scalars["minerals"] = torch.tensor([player.minerals / 5000.0])
    scalars["vespene"] = torch.tensor([player.vespene / 5000.0])
    scalars["food_used"] = torch.tensor([player.food_used / 200.0])
    scalars["food_cap"] = torch.tensor([player.food_cap / 200.0])
    scalars["food_army"] = torch.tensor([player.food_army / 200.0])
    scalars["food_workers"] = torch.tensor([player.food_workers / 200.0])
    scalars["game_loop"] = torch.tensor([obs.observation.game_loop / 30000.0])

    # Income rate estimated by game_state_tracker (see Section 8)
    scalars["mineral_income_rate"] = torch.tensor(
        [game_state_tracker.mineral_income_rate / 100.0]
    )
    # ... etc

    # Upgrades as binary vector
    scalars["upgrades"] = game_state_tracker.get_upgrade_vector()

    # Build order history
    scalars["build_order"] = game_state_tracker.get_build_order_tensor()

    # Enemy estimates from scouting memory
    scalars["enemy_unit_counts_est"] = game_state_tracker.get_enemy_estimate()

    return scalars
```

---

## 4. Neural Network Architecture

### 4.1 Entity Encoder

```python
# model/entity_encoder.py

class EntityEncoder(nn.Module):
    """
    Processes variable-length list of entity feature vectors using
    a Transformer with self-attention, following AlphaStar.

    Input:  entities [B, MAX_ENTITIES, raw_feat_dim], mask [B, MAX_ENTITIES]
    Output: embedded_entity [B, ENTITY_EMBED_DIM]  (pooled)
            entity_embeddings [B, MAX_ENTITIES, ENTITY_EMBED_DIM]  (per-entity)
    """

    def __init__(
        self,
        raw_feat_dim: int,       # size of raw per-entity feature vector (~115)
        embed_dim: int = 128,    # internal embedding dimension
        num_heads: int = 2,
        num_layers: int = 3,
        ff_dim: int = 512,
        max_entities: int = 512,
    ):
        super().__init__()
        # Project raw features to embed_dim
        self.input_projection = nn.Sequential(
            nn.Linear(raw_feat_dim, embed_dim),
            nn.ReLU(),
        )

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            batch_first=True,
            dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # Pooling: mean over non-masked entities
        self.output_projection = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
        )

    def forward(self, entities, mask):
        """
        Args:
            entities: [B, MAX_ENTITIES, raw_feat_dim]
            mask: [B, MAX_ENTITIES] bool, True = real entity

        Returns:
            embedded_entity: [B, embed_dim]
            entity_embeddings: [B, MAX_ENTITIES, embed_dim]
        """
        x = self.input_projection(entities)  # [B, N, embed_dim]

        # Transformer uses additive mask where True = IGNORE
        attn_mask = ~mask  # invert: True = padding = ignore
        x = self.transformer(x, src_key_padding_mask=attn_mask)

        entity_embeddings = x  # [B, N, embed_dim]

        # Mean pooling over real entities
        mask_expanded = mask.unsqueeze(-1).float()  # [B, N, 1]
        pooled = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        embedded_entity = self.output_projection(pooled)  # [B, embed_dim]

        return embedded_entity, entity_embeddings
```

### 4.2 Spatial Encoder

```python
# model/spatial_encoder.py

class ResBlock2D(nn.Module):
    """Standard residual block for 2D convolutions."""
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class SpatialEncoder(nn.Module):
    """
    Processes minimap feature planes + scattered entity embeddings.

    Input:  spatial_planes [B, NUM_PLANES, 64, 64]
            entity_embeddings [B, MAX_ENTITIES, entity_embed_dim]
            entity_positions [B, MAX_ENTITIES, 2]  (x, y in [0, 63])
            entity_mask [B, MAX_ENTITIES]
    Output: embedded_spatial [B, spatial_embed_dim]
            map_skip [B, 128, 8, 8]  (for spatial action head, if needed)
    """

    def __init__(
        self,
        num_planes: int = 14,
        entity_embed_dim: int = 128,
        scatter_dim: int = 32,
        spatial_embed_dim: int = 256,
    ):
        super().__init__()

        # Project entity embeddings for scattering onto map
        self.scatter_projection = nn.Sequential(
            nn.Linear(entity_embed_dim, scatter_dim),
            nn.ReLU(),
        )

        in_channels = num_planes + scatter_dim

        # Initial 1x1 conv to project
        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=1),
            nn.ReLU(),
        )

        # Downsampling: 64x64 -> 32x32 -> 16x16 -> 8x8
        self.downsample = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
        )

        # ResBlocks at 8x8
        self.resblocks = nn.Sequential(
            ResBlock2D(128, kernel_size=3),
            ResBlock2D(128, kernel_size=3),
        )

        # Flatten and project to embedding
        self.output_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, spatial_embed_dim),
            nn.ReLU(),
        )

    def scatter_entities(self, entity_embeddings, entity_positions, entity_mask, B):
        """
        Scatter entity embeddings onto a 64x64 spatial grid.

        For each real entity, place its scatter_dim-sized vector at its (x, y) position.
        If multiple entities share a cell, sum their vectors.
        """
        scattered = torch.zeros(B, 32, 64, 64, device=entity_embeddings.device)
        proj = self.scatter_projection(entity_embeddings)  # [B, N, 32]

        # Quantize positions to grid cells
        pos_x = entity_positions[:, :, 0].long().clamp(0, 63)  # [B, N]
        pos_y = entity_positions[:, :, 1].long().clamp(0, 63)  # [B, N]

        for b in range(B):
            valid = entity_mask[b]  # [N]
            if valid.sum() == 0:
                continue
            vx = pos_x[b][valid]  # [num_valid]
            vy = pos_y[b][valid]
            vp = proj[b][valid]   # [num_valid, 32]

            # scatter_add for efficiency
            indices = vy * 64 + vx  # flatten 2D -> 1D index
            flat_scattered = scattered[b].reshape(32, -1)  # [32, 64*64]
            flat_scattered.scatter_add_(
                1, indices.unsqueeze(0).expand(32, -1), vp.t()
            )

        return scattered

    def forward(self, spatial_planes, entity_embeddings, entity_positions, entity_mask):
        B = spatial_planes.shape[0]

        # Scatter entity info onto map
        scattered = self.scatter_entities(
            entity_embeddings, entity_positions, entity_mask, B
        )

        # Concatenate spatial planes with scattered entity features
        x = torch.cat([spatial_planes, scattered], dim=1)  # [B, NUM_PLANES+32, 64, 64]

        x = self.input_conv(x)
        x = self.downsample(x)
        map_skip = self.resblocks(x)  # [B, 128, 8, 8]

        embedded_spatial = self.output_projection(map_skip)  # [B, 256]

        return embedded_spatial, map_skip
```

### 4.3 Scalar Encoder

```python
# model/scalar_encoder.py

class ScalarEncoder(nn.Module):
    """
    Encodes global game state scalars, upgrade vectors, build order history,
    and unit composition vectors.

    Output: embedded_scalar [B, scalar_embed_dim]
            scalar_context [B, context_dim]  (used for gating in action heads)
    """

    def __init__(
        self,
        num_continuous: int = 12,     # minerals, gas, food_*, game_loop, income, etc.
        num_races: int = 3,
        upgrade_dim: int = 64,        # binary vector of researched upgrades
        unit_count_dim: int = 64,     # own unit type counts
        enemy_count_dim: int = 64,    # estimated enemy unit type counts
        build_order_len: int = 20,
        num_unit_types: int = 256,
        scalar_embed_dim: int = 256,
        context_dim: int = 128,
    ):
        super().__init__()

        # Embed build order sequence through small transformer
        self.bo_unit_embed = nn.Embedding(num_unit_types, 32)
        self.bo_pos_embed = nn.Embedding(build_order_len, 32)
        bo_encoder_layer = nn.TransformerEncoderLayer(
            d_model=32, nhead=2, dim_feedforward=64, batch_first=True
        )
        self.bo_transformer = nn.TransformerEncoder(bo_encoder_layer, num_layers=2)
        self.bo_projection = nn.Sequential(
            nn.Linear(32 * build_order_len, 64),
            nn.ReLU(),
        )

        # Race embeddings
        self.player_race_embed = nn.Embedding(num_races, 8)
        self.opponent_race_embed = nn.Embedding(num_races, 8)

        # Unit count embeddings
        self.own_units_proj = nn.Sequential(
            nn.Linear(unit_count_dim, 64), nn.ReLU()
        )
        self.enemy_units_proj = nn.Sequential(
            nn.Linear(enemy_count_dim, 64), nn.ReLU()
        )

        # Upgrade embedding
        self.upgrade_proj = nn.Sequential(
            nn.Linear(upgrade_dim, 32), nn.ReLU()
        )

        # Continuous scalars
        self.continuous_proj = nn.Sequential(
            nn.Linear(num_continuous, 64), nn.ReLU()
        )

        # Total concatenated size:
        # 64 (continuous) + 8+8 (races) + 64 (bo) + 64 (own_units)
        # + 64 (enemy_units) + 32 (upgrades) = 304
        total_input = 64 + 8 + 8 + 64 + 64 + 64 + 32

        self.output_projection = nn.Sequential(
            nn.Linear(total_input, scalar_embed_dim),
            nn.ReLU(),
        )

        self.context_projection = nn.Sequential(
            nn.Linear(total_input, context_dim),
            nn.ReLU(),
        )

    def forward(self, scalar_dict):
        """
        Args:
            scalar_dict: dictionary containing:
                "continuous": [B, num_continuous]
                "player_race": [B] long
                "opponent_race": [B] long
                "build_order": [B, 20] long (unit type IDs)
                "own_unit_counts": [B, 64]
                "enemy_unit_counts_est": [B, 64]
                "upgrades": [B, 64]
        """
        # Continuous
        cont = self.continuous_proj(scalar_dict["continuous"])

        # Races
        pr = self.player_race_embed(scalar_dict["player_race"])
        opr = self.opponent_race_embed(scalar_dict["opponent_race"])

        # Build order
        bo_ids = scalar_dict["build_order"]  # [B, 20]
        B = bo_ids.shape[0]
        bo_emb = self.bo_unit_embed(bo_ids)  # [B, 20, 32]
        pos_ids = torch.arange(20, device=bo_ids.device).unsqueeze(0).expand(B, -1)
        bo_emb = bo_emb + self.bo_pos_embed(pos_ids)
        bo_emb = self.bo_transformer(bo_emb)  # [B, 20, 32]
        bo_emb = self.bo_projection(bo_emb.reshape(B, -1))  # [B, 64]

        # Unit counts
        own = self.own_units_proj(scalar_dict["own_unit_counts"])
        enemy = self.enemy_units_proj(scalar_dict["enemy_unit_counts_est"])

        # Upgrades
        upg = self.upgrade_proj(scalar_dict["upgrades"])

        # Concatenate all
        combined = torch.cat([cont, pr, opr, bo_emb, own, enemy, upg], dim=-1)

        embedded_scalar = self.output_projection(combined)
        scalar_context = self.context_projection(combined)

        return embedded_scalar, scalar_context
```

### 4.4 Core (LSTM)

```python
# model/core.py

class Core(nn.Module):
    """
    Central LSTM that integrates all encoder outputs and maintains
    temporal memory across game steps.

    AlphaStar used 3-layer LSTM with 384 hidden units per layer.
    We use 2-layer with 256 for compute efficiency.

    Input:  embedded_entity [B, 128]
            embedded_spatial [B, 256]
            embedded_scalar [B, 256]
            prev_hidden: tuple of (h, c) each [num_layers, B, hidden_dim]

    Output: core_output [B, hidden_dim]
            next_hidden: tuple of (h, c)
    """

    def __init__(
        self,
        entity_dim: int = 128,
        spatial_dim: int = 256,
        scalar_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        input_dim = entity_dim + spatial_dim + scalar_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=False,  # we feed one step at a time: [1, B, input_dim]
        )

        # Layer norm on the output (following AlphaStar)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def initial_state(self, batch_size, device):
        """Returns zero-initialized hidden state."""
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h, c)

    def forward(self, embedded_entity, embedded_spatial, embedded_scalar, prev_hidden):
        x = torch.cat([embedded_entity, embedded_spatial, embedded_scalar], dim=-1)
        x = x.unsqueeze(0)  # [1, B, input_dim] — single timestep

        output, next_hidden = self.lstm(x, prev_hidden)

        core_output = self.layer_norm(output.squeeze(0))  # [B, hidden_dim]
        return core_output, next_hidden
```

### 4.5 Action Heads

The macro action space is decomposed auto-regressively:

```
Step 1: action_type     (WHAT to do)
Step 2: delay           (WHEN to do next action, in game steps)
Step 3: target_location (WHERE, if applicable — e.g., expansion location)
```

```python
# model/action_heads.py

# ──────────────────────────────────────────────────────────
# MACRO ACTION SPACE DEFINITION
# ──────────────────────────────────────────────────────────
#
# Unlike AlphaStar which controls individual units, our macro network
# only makes high-level production and strategic decisions.
# The SMPC micro controller handles all unit commands in combat.
#
# Action types are organized by category:

MACRO_ACTIONS = [
    # ── Workers ──
    "train_worker",                    # 0

    # ── Army units (per race, define your subset) ──
    # Protoss example:
    "train_zealot",                    # 1
    "train_stalker",                   # 2
    "train_adept",                     # 3
    "train_sentry",                    # 4
    "train_immortal",                  # 5
    "train_colossus",                  # 6
    "train_disruptor",                 # 7
    "train_phoenix",                   # 8
    "train_void_ray",                  # 9
    "train_carrier",                   # 10
    "train_tempest",                   # 11
    "train_observer",                  # 12
    "train_warp_prism",                # 13
    "train_high_templar",              # 14
    "train_dark_templar",              # 15
    "train_archon",                    # 16

    # ── Buildings ──
    "build_pylon",                     # 17
    "build_gateway",                   # 18
    "build_assimilator",               # 19
    "build_cybernetics_core",          # 20
    "build_twilight_council",          # 21
    "build_forge",                     # 22
    "build_robotics_facility",         # 23
    "build_robotics_bay",              # 24
    "build_stargate",                  # 25
    "build_fleet_beacon",              # 26
    "build_templar_archives",          # 27
    "build_dark_shrine",               # 28
    "build_photon_cannon",             # 29
    "build_shield_battery",            # 30

    # ── Expansion ──
    "expand",                          # 31  (build nexus at natural/third/etc.)

    # ── Upgrades ──
    "research_warpgate",               # 32
    "research_charge",                 # 33
    "research_blink",                  # 34
    "research_glaives",                # 35
    "research_thermal_lance",          # 36
    "research_ground_weapons",         # 37
    "research_ground_armor",           # 38
    "research_shields",                # 39
    "research_air_weapons",            # 40
    "research_air_armor",              # 41

    # ── Strategic commands ──
    "attack_move",                     # 42  (send army out, SMPC takes over on contact)
    "defend",                          # 43  (rally army to defensive position)
    "scout",                           # 44  (send scouting unit)
    "retreat",                         # 45  (pull army back)
    "chronoboost",                     # 46  (Protoss: boost building production)

    # ── No-op ──
    "no_op",                           # 47  (do nothing this frame)
]

NUM_MACRO_ACTIONS = len(MACRO_ACTIONS)  # ~48

# Delay buckets (in game loops, 22.4 loops ≈ 1 second)
DELAY_BUCKETS = [1, 4, 8, 16, 32, 64, 128, 256]
NUM_DELAY_BUCKETS = len(DELAY_BUCKETS)

# Spatial resolution for target location (for building placement, attack target)
SPATIAL_ACTION_RES = 32  # 32x32 grid = 1024 locations


class ActionTypeHead(nn.Module):
    """
    Predicts which macro action to take.

    Uses gated linear unit (GLU) conditioned on scalar_context,
    following AlphaStar's gating mechanism.
    """

    def __init__(self, core_dim=256, context_dim=128, num_actions=NUM_MACRO_ACTIONS):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(core_dim, 256),
            nn.ReLU(),
        )

        # Gate conditioned on scalar context
        self.gate = nn.Sequential(
            nn.Linear(context_dim, 256),
            nn.Sigmoid(),
        )

        self.logits = nn.Linear(256, num_actions)

        # Action embedding for autoregressive conditioning
        self.action_embed = nn.Embedding(num_actions, 64)

    def forward(self, core_output, scalar_context, action_mask=None):
        """
        Args:
            core_output: [B, core_dim]
            scalar_context: [B, context_dim]
            action_mask: [B, num_actions] bool, True = action is AVAILABLE

        Returns:
            action_logits: [B, num_actions]
            action_type: [B] sampled action index
            autoregressive_embed: [B, 64]
        """
        x = self.fc(core_output)
        gate = self.gate(scalar_context)
        x = x * gate  # GLU

        logits = self.logits(x)

        # Mask unavailable actions to -inf
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, float("-inf"))

        # Sample (during play) or argmax (during eval)
        if self.training:
            dist = torch.distributions.Categorical(logits=logits)
            action_type = dist.sample()
        else:
            action_type = logits.argmax(dim=-1)

        autoregressive_embed = self.action_embed(action_type)

        return logits, action_type, autoregressive_embed


class DelayHead(nn.Module):
    """Predicts how many game steps to wait before next decision."""

    def __init__(self, core_dim=256, ar_dim=64, num_buckets=NUM_DELAY_BUCKETS):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(core_dim + ar_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_buckets),
        )

    def forward(self, core_output, autoregressive_embed):
        x = torch.cat([core_output, autoregressive_embed], dim=-1)
        logits = self.fc(x)

        if self.training:
            dist = torch.distributions.Categorical(logits=logits)
            delay_idx = dist.sample()
        else:
            delay_idx = logits.argmax(dim=-1)

        return logits, delay_idx


class SpatialActionHead(nn.Module):
    """
    Predicts target location on a 32x32 grid.
    Used for: building placement, attack-move target, expand location.

    Uses deconvolution from map_skip features, conditioned on the
    action type embedding.
    """

    def __init__(self, map_channels=128, ar_dim=64, resolution=SPATIAL_ACTION_RES):
        super().__init__()
        self.resolution = resolution

        # Broadcast action embedding into spatial dimensions
        self.ar_project = nn.Linear(ar_dim, 128)

        # Upsample from 8x8 to 32x32
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128 + 128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
            # Output: [B, 1, 32, 32]
        )

    def forward(self, map_skip, autoregressive_embed, needs_spatial_mask=None):
        """
        Args:
            map_skip: [B, 128, 8, 8] from spatial encoder
            autoregressive_embed: [B, 64]
            needs_spatial_mask: [B] bool, True if this action needs a location

        Returns:
            spatial_logits: [B, 32*32]
            target_location: [B, 2] (x, y) on the 32x32 grid
        """
        B = map_skip.shape[0]

        # Broadcast AR embedding to spatial dims
        ar = self.ar_project(autoregressive_embed)  # [B, 128]
        ar = ar.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 8)  # [B, 128, 8, 8]

        x = torch.cat([map_skip, ar], dim=1)  # [B, 256, 8, 8]
        x = self.deconv(x)  # [B, 1, 32, 32]

        spatial_logits = x.reshape(B, -1)  # [B, 1024]

        if self.training:
            dist = torch.distributions.Categorical(logits=spatial_logits)
            flat_idx = dist.sample()
        else:
            flat_idx = spatial_logits.argmax(dim=-1)

        target_y = flat_idx // self.resolution
        target_x = flat_idx % self.resolution
        target_location = torch.stack([target_x, target_y], dim=-1)

        return spatial_logits, target_location
```

### 4.6 Full Macro Network

```python
# model/macro_network.py

class MacroNetwork(nn.Module):
    """
    Complete macro strategy network.

    Assembles encoders, core, and action heads into a single module.
    Handles the autoregressive action generation pipeline.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.entity_encoder = EntityEncoder(
            raw_feat_dim=config["entity_feat_dim"],
            embed_dim=config.get("entity_embed_dim", 128),
        )
        self.spatial_encoder = SpatialEncoder(
            num_planes=config["num_spatial_planes"],
        )
        self.scalar_encoder = ScalarEncoder()
        self.core = Core()

        self.action_type_head = ActionTypeHead()
        self.delay_head = DelayHead()
        self.spatial_head = SpatialActionHead()

        # Value head for RL training
        self.value_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs_dict, prev_hidden):
        """
        Args:
            obs_dict: {
                "entities": [B, MAX_ENTITIES, feat_dim],
                "entity_mask": [B, MAX_ENTITIES],
                "entity_positions": [B, MAX_ENTITIES, 2],
                "spatial": [B, NUM_PLANES, 64, 64],
                "scalars": dict of scalar tensors,
                "action_mask": [B, NUM_MACRO_ACTIONS],
            }
            prev_hidden: LSTM hidden state tuple

        Returns:
            MacroOutput dataclass with all logits, actions, value, hidden
        """
        # ── Encode ──
        embedded_entity, entity_embeddings = self.entity_encoder(
            obs_dict["entities"], obs_dict["entity_mask"]
        )

        embedded_spatial, map_skip = self.spatial_encoder(
            obs_dict["spatial"],
            entity_embeddings,
            obs_dict["entity_positions"],
            obs_dict["entity_mask"],
        )

        embedded_scalar, scalar_context = self.scalar_encoder(
            obs_dict["scalars"]
        )

        # ── Core ──
        core_output, next_hidden = self.core(
            embedded_entity, embedded_spatial, embedded_scalar, prev_hidden
        )

        # ── Action heads (auto-regressive) ──
        action_logits, action_type, ar_embed = self.action_type_head(
            core_output, scalar_context, obs_dict.get("action_mask")
        )

        delay_logits, delay_idx = self.delay_head(core_output, ar_embed)

        spatial_logits, target_location = self.spatial_head(map_skip, ar_embed)

        # ── Value ──
        value = self.value_head(core_output).squeeze(-1)  # [B]

        return MacroOutput(
            action_type=action_type,
            action_logits=action_logits,
            delay_idx=delay_idx,
            delay_logits=delay_logits,
            target_location=target_location,
            spatial_logits=spatial_logits,
            value=value,
            hidden=next_hidden,
        )


@dataclass
class MacroOutput:
    action_type: torch.Tensor       # [B] int
    action_logits: torch.Tensor     # [B, NUM_MACRO_ACTIONS]
    delay_idx: torch.Tensor         # [B] int
    delay_logits: torch.Tensor      # [B, NUM_DELAY_BUCKETS]
    target_location: torch.Tensor   # [B, 2] int
    spatial_logits: torch.Tensor    # [B, 1024]
    value: torch.Tensor             # [B] float
    hidden: tuple                   # LSTM state
```

---

## 5. Action Masking (Critical for Training Stability)

The network must **never** output an illegal action. Compute an action mask every step.

```python
# action_masking.py

def compute_action_mask(obs, game_state_tracker) -> torch.Tensor:
    """
    Returns a boolean tensor of shape [NUM_MACRO_ACTIONS] where
    True = this action can be executed right now.

    Check:
    - Do we have the resources (minerals, gas)?
    - Do we have the prerequisite buildings / tech?
    - Do we have available production facilities (not busy)?
    - Do we have supply room?
    - Is the action valid for our race?
    """
    mask = torch.zeros(NUM_MACRO_ACTIONS, dtype=torch.bool)

    player = obs.observation.player
    minerals = player.minerals
    vespene = player.vespene
    food_avail = player.food_cap - player.food_used

    tracker = game_state_tracker

    # Example for Protoss:
    # train_worker (Probe)
    if minerals >= 50 and food_avail >= 1 and tracker.has_idle_nexus():
        mask[0] = True

    # train_zealot
    if minerals >= 100 and food_avail >= 2 and tracker.has_available("Gateway"):
        mask[1] = True

    # train_stalker
    if (minerals >= 125 and vespene >= 50 and food_avail >= 2
            and tracker.has_available("Gateway")
            and tracker.has_building("CyberneticsCore")):
        mask[2] = True

    # ... continue for all actions ...

    # build_pylon
    if minerals >= 100:
        mask[17] = True

    # expand
    if minerals >= 400:
        mask[31] = True

    # no_op is always available
    mask[47] = True

    return mask
```

---

## 6. Game State Tracker (Stateful Across Steps)

```python
# game_state_tracker.py

class GameStateTracker:
    """
    Maintains game state that accumulates across timesteps.
    Tracks information that PySC2 doesn't give directly per-obs:
    - Income rates (computed from delta minerals over time)
    - Scouting memory (what enemy units we saw and when)
    - Build order history (sequence of buildings constructed)
    - Building completion tracking
    """

    def __init__(self, player_race: str):
        self.player_race = player_race
        self.step_count = 0

        # Income tracking
        self.prev_minerals = 0
        self.prev_vespene = 0
        self.prev_game_loop = 0
        self.mineral_income_rate = 0.0
        self.vespene_income_rate = 0.0

        # Scouting memory: unit_type_id -> {count, last_seen_loop, positions}
        self.enemy_memory = {}

        # Build order: list of unit_type_ids of buildings we've constructed
        self.build_order = []

        # Our buildings and units by type for mask computation
        self.own_buildings = {}   # unit_type -> count
        self.own_units = {}       # unit_type -> count

        # Track which production facilities are busy
        self.busy_buildings = set()

    def update(self, obs):
        """Call once per game step with the new observation."""
        game_loop = obs.observation.game_loop
        player = obs.observation.player

        # ── Income rate estimation ──
        dt = game_loop - self.prev_game_loop
        if dt > 0:
            self.mineral_income_rate = (
                (player.minerals - self.prev_minerals + self._minerals_spent_this_step)
                / dt * 22.4  # convert to per-second
            )
            self.vespene_income_rate = (
                (player.vespene - self.prev_vespene + self._vespene_spent_this_step)
                / dt * 22.4
            )
        self.prev_minerals = player.minerals
        self.prev_vespene = player.vespene
        self.prev_game_loop = game_loop

        # ── Scan visible units ──
        raw_units = obs.observation.raw_data.units
        current_own = {}
        current_own_buildings = {}

        for unit in raw_units:
            if unit.alliance == SELF:
                utype = unit.unit_type
                if is_building(utype):
                    current_own_buildings[utype] = current_own_buildings.get(utype, 0) + 1
                else:
                    current_own[utype] = current_own.get(utype, 0) + 1

                # Detect new buildings for build order
                if is_building(utype) and unit.build_progress == 1.0:
                    if utype not in self._completed_buildings:
                        self._completed_buildings.add(unit.tag)
                        self.build_order.append(utype)

            elif unit.alliance == ENEMY:
                utype = unit.unit_type
                self.enemy_memory[utype] = {
                    "count": self.enemy_memory.get(utype, {}).get("count", 0),
                    "last_seen": game_loop,
                }
                # Update count: take max of what we've seen at once
                visible_count = sum(
                    1 for u in raw_units
                    if u.alliance == ENEMY and u.unit_type == utype
                )
                self.enemy_memory[utype]["count"] = max(
                    self.enemy_memory[utype]["count"], visible_count
                )

        self.own_buildings = current_own_buildings
        self.own_units = current_own
        self.step_count += 1

    def get_enemy_estimate(self) -> torch.Tensor:
        """Returns [64] vector of estimated enemy unit counts."""
        vec = torch.zeros(64)
        for utype, info in self.enemy_memory.items():
            idx = UNIT_TYPE_TO_INDEX.get(utype, None)
            if idx is not None and idx < 64:
                vec[idx] = info["count"]
        return vec

    def get_build_order_tensor(self) -> torch.Tensor:
        """Returns [20] long tensor of first 20 building type indices."""
        bo = torch.zeros(20, dtype=torch.long)
        for i, utype in enumerate(self.build_order[:20]):
            bo[i] = UNIT_TYPE_TO_INDEX.get(utype, 0)
        return bo

    def get_upgrade_vector(self) -> torch.Tensor:
        """Returns [64] binary vector of researched upgrades."""
        # Populated from obs.observation.raw_data.player.upgrade_ids
        vec = torch.zeros(64)
        for uid in self._researched_upgrades:
            idx = UPGRADE_TO_INDEX.get(uid, None)
            if idx is not None and idx < 64:
                vec[idx] = 1.0
        return vec

    def has_building(self, building_name: str) -> bool:
        type_id = BUILDING_NAME_TO_TYPE[building_name]
        return self.own_buildings.get(type_id, 0) > 0

    def has_available(self, building_name: str) -> bool:
        """Has at least one of this building type that is not busy."""
        type_id = BUILDING_NAME_TO_TYPE[building_name]
        total = self.own_buildings.get(type_id, 0)
        busy = sum(1 for tag in self.busy_buildings if self._tag_type.get(tag) == type_id)
        return total - busy > 0
```

---

## 7. Macro-to-Micro Interface

This defines the contract between the macro network and the SMPC micro controller.

```python
# interface.py

@dataclass
class MacroDecision:
    """Output of the macro network, consumed by the game executor."""
    action_type: str              # e.g., "train_stalker", "attack_move", "expand"
    delay_game_loops: int         # how many loops before next macro decision
    target_location: tuple[int, int] | None  # (x, y) in world coords, if applicable

@dataclass
class EngagementRequest:
    """Sent from macro layer to SMPC when combat is needed."""
    army_unit_tags: list[int]     # which units to control
    objective: str                # "attack", "defend", "retreat"
    target_position: tuple[float, float]  # world coordinate
    enemy_composition_estimate: dict[str, int]  # unit_type -> count

@dataclass
class EngagementResult:
    """Returned by SMPC after an engagement resolves."""
    outcome: str                  # "won", "lost", "traded", "ongoing"
    units_lost: list[int]         # tags of our dead units
    units_killed_estimate: int    # how many enemy units destroyed
    remaining_army_supply: int

class MacroMicroInterface:
    """
    Manages the handoff between macro strategy and micro control.

    The macro network runs continuously and makes production/economy decisions.
    When it issues an attack/defend command, or when enemy units are detected
    near our base, we trigger the SMPC micro controller.

    The SMPC controller takes over unit commands for the engagement.
    Once the engagement resolves, control returns to macro.
    """

    def __init__(self):
        self.engagement_active = False
        self.current_engagement = None

    def should_engage_smpc(self, obs, macro_decision) -> bool:
        """
        Returns True if we should hand off to SMPC micro controller.

        Triggers:
        1. Macro issued "attack_move" or "defend"
        2. Enemy combat units detected within fight_radius of our army
        3. Enemy attacking our base
        """
        if macro_decision.action_type in ("attack_move", "defend", "retreat"):
            return True

        # Check for nearby enemies (within 15 world units of our army centroid)
        army_centroid = compute_army_centroid(obs)
        enemy_nearby = any(
            distance(unit.pos, army_centroid) < 15.0
            for unit in obs.observation.raw_data.units
            if unit.alliance == ENEMY and is_combat_unit(unit.unit_type)
        )
        return enemy_nearby

    def create_engagement_request(self, obs, macro_decision) -> EngagementRequest:
        """Package up what SMPC needs to run the fight."""
        army_tags = [
            u.tag for u in obs.observation.raw_data.units
            if u.alliance == SELF and is_combat_unit(u.unit_type)
        ]
        return EngagementRequest(
            army_unit_tags=army_tags,
            objective=macro_decision.action_type,
            target_position=macro_decision.target_location,
            enemy_composition_estimate=self.game_state_tracker.enemy_memory,
        )
```

---

## 8. Training Pipeline

### 8.1 Phase 1: Supervised Learning (Behavioral Cloning)

Train on the Blizzard SC2 replay dataset. Predict human players' macro decisions at each timestep.

```python
# training/supervised.py

class ReplayDataset(torch.utils.data.Dataset):
    """
    Parses SC2 replay files and extracts (observation, action) pairs.

    Each sample is one game step where a macro-relevant action was taken.
    We filter to only macro actions (build, train, research, expand)
    and skip micro commands (move, attack individual units).

    Source: https://github.com/Blizzard/s2client-proto
    The replay pack contains millions of games across all leagues.
    Filter to Diamond+ for higher quality play.
    """

    def __init__(self, replay_dir: str, race: str = "Protoss", min_mmr: int = 4000):
        self.samples = []
        self.race = race

        for replay_path in glob.glob(f"{replay_dir}/**/*.SC2Replay", recursive=True):
            try:
                self._parse_replay(replay_path)
            except Exception as e:
                continue  # skip corrupt replays

    def _parse_replay(self, replay_path):
        """
        Use s2protocol or PySC2 replay parser to extract:
        1. Observations at each game step
        2. Actions taken (filtered to macro actions only)
        3. Game outcome (win/loss) for value target

        Pseudocode:
        """
        replay = load_replay(replay_path)

        if replay.player_race != self.race:
            return
        if replay.mmr < self.min_mmr:
            return

        tracker = GameStateTracker(self.race)
        for step in replay.steps:
            obs = step.observation
            action = step.action

            tracker.update(obs)

            # Filter: only keep steps where a macro action was taken
            macro_action = classify_action_as_macro(action)
            if macro_action is None:
                continue

            obs_dict = build_obs_dict(obs, tracker)
            self.samples.append({
                "obs": obs_dict,
                "action_type": macro_action.type_index,
                "delay": macro_action.delay_bucket,
                "target_location": macro_action.target_loc,
                "game_result": replay.result,  # 1.0 = win, 0.0 = loss
            })

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)


def train_supervised(model, dataset, config):
    """
    Behavioral cloning training loop.

    Loss = action_type_CE + delay_CE + spatial_CE + value_MSE

    Run on RTX 3090. Expect ~12-24 hours for initial convergence
    on a few hundred thousand replay samples.
    """
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])  # 1e-4

    for epoch in range(config["num_epochs"]):
        for batch in loader:
            optimizer.zero_grad()

            # Unpack batch
            obs = batch["obs"]        # dict of tensors, already on device
            target_action = batch["action_type"]   # [B]
            target_delay = batch["delay"]          # [B]
            target_loc = batch["target_location"]  # [B, 2]
            target_value = batch["game_result"]    # [B]

            # Forward pass
            # NOTE: For supervised training, we process sequences with teacher forcing.
            # Feed the hidden state forward across steps within the same game.
            # For simplicity, can also train on individual steps with zero hidden state
            # (works but worse — sequential training is better).
            hidden = model.core.initial_state(B, device)
            output = model(obs, hidden)

            # Losses
            action_loss = F.cross_entropy(output.action_logits, target_action)
            delay_loss = F.cross_entropy(output.delay_logits, target_delay)

            # Spatial loss only for actions that have a spatial target
            needs_spatial = get_spatial_mask(target_action)  # [B] bool
            if needs_spatial.any():
                target_flat = target_loc[:, 1] * 32 + target_loc[:, 0]  # [B]
                spatial_loss = F.cross_entropy(
                    output.spatial_logits[needs_spatial],
                    target_flat[needs_spatial],
                )
            else:
                spatial_loss = torch.tensor(0.0)

            value_loss = F.mse_loss(output.value, target_value)

            total_loss = (
                action_loss
                + 0.5 * delay_loss
                + 0.5 * spatial_loss
                + 0.25 * value_loss
            )

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Log metrics
            log({
                "action_loss": action_loss.item(),
                "delay_loss": delay_loss.item(),
                "spatial_loss": spatial_loss.item(),
                "value_loss": value_loss.item(),
                "action_accuracy": (output.action_type == target_action).float().mean(),
            })
```

### 8.2 Phase 2: Self-Play Reinforcement Learning

After supervised pretraining, refine with self-play using V-trace (as in AlphaStar).

```python
# training/self_play.py

class SelfPlayWorker:
    """
    Runs one headless SC2 game instance.
    Collects trajectories for the learner.

    Deploy one per CPU core on the 22-core laptop.
    Each worker runs a game, collects a trajectory, sends it to the
    learner process, then starts a new game.
    """

    def __init__(self, model_weights_path: str, worker_id: int):
        self.env = create_sc2_env(headless=True)
        self.model = MacroNetwork(config)
        self.model.load_state_dict(torch.load(model_weights_path))
        self.model.eval()
        self.worker_id = worker_id

    def collect_trajectory(self) -> Trajectory:
        """
        Play one full game, return the trajectory.

        A trajectory is a list of (obs, action, reward, done) tuples.
        """
        obs = self.env.reset()
        hidden = self.model.core.initial_state(1, "cpu")
        tracker = GameStateTracker(RACE)
        trajectory = []

        while True:
            tracker.update(obs)
            obs_dict = build_obs_dict(obs, tracker)
            action_mask = compute_action_mask(obs, tracker)
            obs_dict["action_mask"] = action_mask.unsqueeze(0)

            with torch.no_grad():
                output = self.model(obs_dict, hidden)
            hidden = output.hidden

            # Convert to SC2 action and step
            macro_decision = translate_to_macro_decision(output)
            sc2_action = translate_to_sc2_action(macro_decision, obs)
            next_obs, reward, done = self.env.step(sc2_action)

            trajectory.append(TrajectoryStep(
                obs=obs_dict,
                action_type=output.action_type.item(),
                delay_idx=output.delay_idx.item(),
                target_loc=output.target_location.squeeze(0),
                action_logits=output.action_logits.squeeze(0),
                delay_logits=output.delay_logits.squeeze(0),
                spatial_logits=output.spatial_logits.squeeze(0),
                value=output.value.item(),
                reward=reward,
                done=done,
            ))

            if done:
                break
            obs = next_obs

        return Trajectory(steps=trajectory)


def train_self_play(model, config):
    """
    V-trace RL training loop.

    Architecture:
    - 20 SelfPlayWorker processes (on CPU, one per core, leaving 2 for system)
    - 1 Learner process (on GPU — the RTX 4080 on the laptop)
    - Workers periodically sync model weights from the learner

    Reward design:
    - +1.0 for winning the game
    - -1.0 for losing
    - Small shaped rewards (optional, helps early training):
        +0.001 per worker produced (up to saturation)
        +0.005 per expansion taken
        -0.01 per supply blocked second
        +0.002 per enemy unit killed (estimated)
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=config["rl_lr"])  # 3e-5

    # Queue for workers to submit trajectories
    trajectory_queue = mp.Queue(maxsize=100)

    # Launch workers
    workers = []
    for i in range(config["num_workers"]):  # 20
        w = SelfPlayWorker(model_path, worker_id=i)
        p = mp.Process(target=worker_loop, args=(w, trajectory_queue))
        p.start()
        workers.append(p)

    # Learner loop
    for step in range(config["max_train_steps"]):
        # Collect batch of trajectories
        batch = collect_batch(trajectory_queue, config["batch_size"])

        # Compute V-trace targets
        # See IMPALA paper (Espeholt et al. 2018) for V-trace algorithm
        vtrace_targets = compute_vtrace(
            behavior_logits=batch.action_logits,  # logits from the worker's policy
            target_logits=model(batch.obs, batch.hidden).action_logits,  # current policy
            actions=batch.action_types,
            rewards=batch.rewards,
            dones=batch.dones,
            values=batch.values,
            gamma=config["gamma"],  # 0.999 (long horizon game)
            rho_bar=1.0,
            c_bar=1.0,
        )

        # Policy gradient loss (using V-trace advantages)
        advantages = vtrace_targets.vs - batch.values
        pg_loss = -(
            torch.distributions.Categorical(logits=batch.target_action_logits)
            .log_prob(batch.action_types)
            * advantages.detach()
        ).mean()

        # Value loss
        value_loss = F.mse_loss(batch.target_values, vtrace_targets.vs.detach())

        # Entropy bonus (encourages exploration)
        entropy = torch.distributions.Categorical(
            logits=batch.target_action_logits
        ).entropy().mean()

        # KL divergence from supervised policy (prevents catastrophic forgetting)
        # Load the supervised policy's logits for the same states
        kl_loss = compute_kl_from_supervised(
            batch.target_action_logits, batch.supervised_logits
        )

        total_loss = (
            pg_loss
            + config["value_coeff"] * value_loss    # 0.5
            - config["entropy_coeff"] * entropy      # 0.01
            + config["kl_coeff"] * kl_loss           # 0.1 (anneal to 0 over time)
        )

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Periodically save weights for workers to reload
        if step % config["sync_interval"] == 0:
            torch.save(model.state_dict(), model_path)
```

---

## 9. Runtime Agent Loop

```python
# agent.py

class MacroAgent:
    """
    The main agent that runs during games.
    Integrates the macro network with the SMPC micro controller.
    """

    def __init__(self, model_path: str, race: str = "Protoss"):
        self.model = MacroNetwork(CONFIG)
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
        self.model.cuda()

        self.tracker = GameStateTracker(race)
        self.hidden = None
        self.interface = MacroMicroInterface()

        self.steps_until_next_macro = 0

    def step(self, obs) -> list:
        """
        Called every game step by PySC2.

        Returns a list of sc2 actions to execute.
        """
        self.tracker.update(obs)

        # ── Check if SMPC should handle this step ──
        if self.interface.engagement_active:
            # SMPC micro controller is driving
            result = self.smpc_controller.step(obs)
            if result.done:
                self.interface.engagement_active = False
            return result.actions

        # ── Delay: skip macro decision if waiting ──
        self.steps_until_next_macro -= 1
        if self.steps_until_next_macro > 0:
            return [actions.FUNCTIONS.no_op()]

        # ── Run macro network ──
        obs_dict = self._build_obs_dict(obs)

        if self.hidden is None:
            self.hidden = self.model.core.initial_state(1, "cuda")

        with torch.no_grad():
            output = self.model(obs_dict, self.hidden)
        self.hidden = output.hidden

        # ── Decode macro decision ──
        macro_decision = MacroDecision(
            action_type=MACRO_ACTIONS[output.action_type.item()],
            delay_game_loops=DELAY_BUCKETS[output.delay_idx.item()],
            target_location=self._grid_to_world(output.target_location[0]),
        )

        self.steps_until_next_macro = macro_decision.delay_game_loops

        # ── Check for engagement handoff ──
        if self.interface.should_engage_smpc(obs, macro_decision):
            engagement = self.interface.create_engagement_request(obs, macro_decision)
            self.smpc_controller.begin_engagement(engagement)
            self.interface.engagement_active = True
            return self.smpc_controller.step(obs).actions

        # ── Translate macro decision to SC2 action ──
        return self._execute_macro_decision(macro_decision, obs)

    def _execute_macro_decision(self, decision, obs) -> list:
        """
        Converts a MacroDecision into concrete PySC2 FunctionCalls.

        Examples:
        - "train_stalker" -> select available Gateway, issue Train_Stalker
        - "build_pylon" -> select worker, issue Build_Pylon at target_location
        - "expand" -> select worker, issue Build_Nexus at expansion location
        - "research_blink" -> select Twilight Council, issue Research_Blink
        """
        action_name = decision.action_type

        if action_name == "no_op":
            return [actions.FUNCTIONS.no_op()]

        if action_name.startswith("train_"):
            return self._train_unit(action_name, obs)
        elif action_name.startswith("build_"):
            return self._build_structure(action_name, decision.target_location, obs)
        elif action_name.startswith("research_"):
            return self._research_upgrade(action_name, obs)
        elif action_name == "expand":
            return self._expand(decision.target_location, obs)
        elif action_name in ("attack_move", "defend", "retreat", "scout"):
            # These trigger SMPC handoff (handled above) or simple move command
            return self._strategic_move(action_name, decision.target_location, obs)
        elif action_name == "chronoboost":
            return self._chronoboost(obs)

        return [actions.FUNCTIONS.no_op()]

    def _build_obs_dict(self, obs) -> dict:
        """Assemble all observation tensors for the network."""
        entities, mask = extract_entity_features(obs)
        spatial = extract_spatial_features(obs)
        scalars = extract_scalar_features(obs, self.tracker)
        action_mask = compute_action_mask(obs, self.tracker)
        positions = extract_entity_positions(obs)

        return {
            "entities": entities.unsqueeze(0).cuda(),
            "entity_mask": mask.unsqueeze(0).cuda(),
            "entity_positions": positions.unsqueeze(0).cuda(),
            "spatial": spatial.unsqueeze(0).cuda(),
            "scalars": {k: v.unsqueeze(0).cuda() for k, v in scalars.items()},
            "action_mask": action_mask.unsqueeze(0).cuda(),
        }
```

---

## 10. Hard-Coded Safety Rails

These override the NN to prevent catastrophic macro mistakes:

```python
# safety_rails.py

def apply_macro_guardrails(decision: MacroDecision, obs, tracker) -> MacroDecision:
    """
    Override the NN decision if it violates basic macro hygiene rules.
    These are universally correct and prevent the NN from
    learning degenerate strategies.
    """
    player = obs.observation.player

    # Rule 1: Never stop making workers before saturation (16 per base * num_bases)
    ideal_workers = tracker.num_bases * 16 + tracker.num_gas * 3
    if player.food_workers < min(ideal_workers, 70):
        if decision.action_type != "train_worker" and tracker.has_idle_nexus():
            # Force worker production if we're under-saturated
            if player.minerals >= 50 and player.food_cap > player.food_used:
                decision = MacroDecision("train_worker", 1, None)

    # Rule 2: Always build supply before getting supply blocked
    supply_buffer = player.food_cap - player.food_used
    pending_supply = tracker.count_in_progress("Pylon") * 8
    if supply_buffer + pending_supply < 4 and player.food_cap < 200:
        if player.minerals >= 100:
            decision = MacroDecision("build_pylon", 1, find_pylon_location(obs))

    # Rule 3: Don't queue more than 2 units per production building
    # (prevents floating resources in queues)
    if decision.action_type.startswith("train_"):
        building_type = get_production_building(decision.action_type)
        if tracker.avg_queue_length(building_type) > 2:
            decision = MacroDecision("no_op", 8, None)

    # Rule 4: Build gas at reasonable timings
    if (tracker.num_gas < tracker.num_bases * 2
            and player.minerals >= 75
            and tracker.has_building("CyberneticsCore")):
        if tracker.gas_starved():  # vespene < 25 and need gas units
            decision = MacroDecision("build_assimilator", 1, find_gas_location(obs))

    return decision
```

---

## 11. File Structure

```
sc2_macro_bot/
├── README.md
├── requirements.txt
├── config.py                    # All hyperparameters and constants
│
├── features/
│   ├── entity_features.py       # Section 3.1
│   ├── spatial_features.py      # Section 3.2
│   ├── scalar_features.py       # Section 3.3
│   ├── action_masking.py        # Section 5
│   └── constants.py             # UNIT_TYPE_TO_INDEX, etc.
│
├── model/
│   ├── entity_encoder.py        # Section 4.1
│   ├── spatial_encoder.py       # Section 4.2
│   ├── scalar_encoder.py        # Section 4.3
│   ├── core.py                  # Section 4.4
│   ├── action_heads.py          # Section 4.5
│   └── macro_network.py         # Section 4.6
│
├── game/
│   ├── game_state_tracker.py    # Section 6
│   ├── interface.py             # Section 7
│   ├── safety_rails.py          # Section 10
│   └── action_translator.py    # Macro decision -> PySC2 FunctionCall
│
├── training/
│   ├── replay_parser.py         # Parse Blizzard replays
│   ├── supervised.py            # Section 8.1
│   ├── self_play.py             # Section 8.2
│   └── vtrace.py                # V-trace implementation
│
├── agent.py                     # Section 9 — runtime agent
└── run.py                       # Entry point: launch SC2 + agent
```

---

## 12. Hyperparameter Summary

| Parameter | Value | Notes |
|---|---|---|
| MAX_ENTITIES | 512 | Pad/truncate entity list |
| ENTITY_EMBED_DIM | 128 | Transformer hidden dim |
| ENTITY_TRANSFORMER_LAYERS | 3 | Self-attention layers |
| ENTITY_TRANSFORMER_HEADS | 2 | Attention heads |
| SPATIAL_RESOLUTION | 64 | Minimap encoding resolution |
| SPATIAL_EMBED_DIM | 256 | Flattened spatial embedding |
| SCALAR_EMBED_DIM | 256 | Scalar branch output |
| CORE_HIDDEN_DIM | 256 | LSTM hidden size |
| CORE_NUM_LAYERS | 2 | LSTM depth |
| NUM_MACRO_ACTIONS | ~48 | Race-dependent |
| SPATIAL_ACTION_RES | 32 | Target location grid |
| SL_LEARNING_RATE | 1e-4 | Adam, supervised phase |
| SL_BATCH_SIZE | 256 | Per GPU |
| SL_EPOCHS | 30 | On filtered replay data |
| RL_LEARNING_RATE | 3e-5 | Adam, self-play phase |
| RL_GAMMA | 0.999 | Long horizon discount |
| RL_ENTROPY_COEFF | 0.01 | Exploration bonus |
| RL_VALUE_COEFF | 0.5 | Value loss weight |
| RL_NUM_WORKERS | 20 | Parallel game instances |
| TOTAL_PARAMS | ~12M | Fits easily on RTX 4080 |

---

## 13. Notes for Integration with SMPC Micro

1. **The macro network runs at a lower frequency than micro.** Macro makes a decision every `delay_game_loops` steps (typically 8–256 game loops). Micro runs every game loop during engagements.

2. **The handoff is clean:** when `MacroMicroInterface.should_engage_smpc()` returns True, the macro network stops issuing unit commands. It continues tracking game state and can still issue production/building commands in the background. The SMPC controller takes exclusive control of army units until the engagement resolves.

3. **Reward signal flows both ways:** the macro network's value function should account for engagement outcomes. If SMPC wins a fight decisively, the macro network should learn that the army composition and timing it chose were good. Wire the `EngagementResult` back into the macro reward signal during RL training.

4. **State is shared:** both systems read from the same `GameStateTracker`. The macro network writes production/economy decisions. The SMPC reads army composition and enemy estimates.

5. **During supervised training, micro actions are ignored.** The replay parser only extracts macro decisions (build, train, research, expand) and skips all unit movement/attack commands.
