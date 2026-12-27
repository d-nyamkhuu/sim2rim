# Third-Party Assets & Licensing

`sim2rim`'s source code is licensed under the **[MIT License](../LICENSE)**. Third-party tools and datasets used with `sim2rim` retain their own licenses as documented below.

## Production provenance

Sim2Rim reuses the renderer, procedural artwork, crowd, environment maps, export formats and
production orchestration from sim2rim commit `33bf4ce`. The simulation, poses and event
timing come from `sim2rim.engine` via `sim2rim.bridge`. No motion capture recordings are required.
The [production guide](PRODUCTION.md) describes installation and worker setup.

| Component | Source | License | Checked in |
| --- | --- | --- | --- |
| Production source | sim2rim | [MIT](../LICENSE) | Yes |
| Blender | [blender.org](https://www.blender.org) | GPL-3.0-or-later | No |
| MPFB 2.0.18 extension | [Blender Extensions](https://extensions.blender.org/add-ons/mpfb/) | GPL-3.0-or-later | No |
| MakeHuman mesh, targets, rig, skin and clothing | [MakeHuman](https://static.makehumancommunity.org/assets/assetpacks.html) | CC0 | No, see `tools/mpfb/setup.sh` |
| Crowd meshes | Derived from MakeHuman CC0 packs | CC0 | Yes |
| Environment maps | [Poly Haven](https://polyhaven.com/hdris) | CC0 | Yes |
| DejaVu Sans Bold | [DejaVu Fonts](https://dejavu-fonts.github.io/) | [Bundled font license](../sim2rim/assets/fonts/LICENSE) | Yes |
| Courts, logos, kits, balls, sponsor boards | Generated procedurally by `sim2rim/assets/` | MIT | Generated at runtime |

The evaluation package contains the prior project's manual player boxes
(`tools/evaluation/nba_players.csv`) and source URLs and hashes
(`tools/evaluation/nba_sources.json`). The source videos are external and are not
distributed with Sim2Rim. The wheel includes the font license and this manifest.
The [Docker image](../docker/Dockerfile) additionally contains Blender and MPFB.
Redistribution of those components is subject to their GPL terms.

## Environment HDRIs (`assets/hdri/`)

| Asset | Source | License | Used For |
| :--- | :--- | :--- | :--- |
| `assets/hdri/indoor/gym_01_2k.hdr` | https://polyhaven.com/a/gym_01 | CC0 | World lighting / background (indoor) |
| `assets/hdri/indoor/school_hall_2k.hdr` | https://polyhaven.com/a/school_hall | CC0 | World lighting / background (indoor) |
| `assets/hdri/indoor/crossfit_gym_2k.hdr` | https://polyhaven.com/a/crossfit_gym | CC0 | World lighting / background (indoor) |
| `assets/hdri/indoor/events_hall_interior_2k.hdr` | https://polyhaven.com/a/events_hall_interior | CC0 | World lighting / background (indoor) |
| `assets/hdri/indoor/empty_warehouse_01_2k.hdr` | https://polyhaven.com/a/empty_warehouse_01 | CC0 | World lighting / background (indoor) |
| `assets/hdri/outdoor/netball_court_2k.hdr` | https://polyhaven.com/a/netball_court | CC0 | World lighting / background (outdoor) |
| `assets/hdri/outdoor/park_parking_2k.hdr` | https://polyhaven.com/a/park_parking | CC0 | World lighting / background (outdoor) |
| `assets/hdri/outdoor/abandoned_parking_2k.hdr` | https://polyhaven.com/a/abandoned_parking | CC0 | World lighting / background (outdoor) |
| `assets/hdri/outdoor/belfast_sunset_2k.hdr` | https://polyhaven.com/a/belfast_sunset | CC0 | World lighting / background (outdoor) |

All other textures (court floors, jerseys, balls, crowd, ad boards) are generated procedurally by `sim2rim/assets/textures.py` and `sim2rim/assets/floors.py`; brand and team names are generated from random syllables.

---

## Spectators (`assets/crowd/c1_*.npz`)

The 60 checked-in spectators use the MakeHuman CC0 packs installed by
`tools/mpfb/setup.sh`. Each spectator has a detailed courtside mesh and a
lighter version for distant rows. Both levels share a pose and include
baked corner colours for skin, eyes, brows, hair, clothing and shoes.
Jackets and shirts have a separate tint mask. The source garments are
`male_casualsuit02–06`, `male_elegantsuit01`, `female_casualsuit01–02` and
`shoes01–06`. Some models wear `wdg_scruffy_beard`. No MPFB code is
included in the meshes. The resulting data is licensed **CC0-1.0**.

The production renderer loads these meshes without MPFB. To rebuild the
library after installing the extension and the CC0 data, run
`blender -b --factory-startup -P tools/build_crowd.py -- assets 60`.
An external `SIM2RIM_ASSETS_DIR` may supply a custom crowd, including
older single-level meshes. For an unmodified copy of the original 60
single-level assets, the renderer automatically uses the current bundled
library and leaves the external files alone.

---

## Generated Graphics

Team names, emblems, wordmarks, sponsor panels, banners, kit lettering, and floor surfaces are drawn by `sim2rim/assets/naming.py`, `sim2rim/assets/logos.py`, `sim2rim/assets/kits.py`, and `sim2rim/assets/floors.py` from random syllables and procedural geometry. Blocklists filter names that collide with real cities, clubs, brands, or three-letter club codes; the lists are best-effort, so review generated names before publishing a dataset.

---

## Human Bodies (MakeHuman CC0 Data & MPFB 2.0.18)

| Asset | Source | License | Used For |
| :--- | :--- | :--- | :--- |
| `mpfb-2.0.18.zip` (SHA-256 `c075b3e9…`) → `assets/addons/mpfb_src/data/` | https://extensions.blender.org/add-ons/mpfb/ | **Data (base mesh, targets, rigs, weights): CC0-1.0**; MPFB *code*: **GPL-3.0** | Base mesh `3dobjs/base.obj`, macro targets (`targets/macrodetails/**`), game-engine rig + skin weights (`rigs/standard/*.game_engine.json`) |
| `makehuman_system_assets_cc0.zip` | https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html | **CC0-1.0** | Skins (young/middle-age × african/asian/caucasian), hair (`short01/02/04`, `afro01`, `ponytail01`, `braid01`), eyebrows, eyelashes, eyes + iris textures, sneakers |
| `skins01_cc0.zip`, `skins02_cc0.zip` | https://static.makehumancommunity.org/assets/assetpacks/skins01.html, `skins02.html` | **CC0-1.0** | Extra skins (`mindfront` African middle-age male, Aksel) |
| `hair01_cc0.zip` | https://static.makehumancommunity.org/assets/assetpacks/hair01.html | **CC0-1.0** | Hair (`cortu_short_messy_hair`, `rehmanpolanski_hair_bun_brown`, `elvs_french_braid_variation`) |

Run `tools/mpfb/setup.sh` to fetch the pinned archives, verify checksums and install the extension.
Use `--data-only` to install only the source data. The downloaded packs, extracted data,
and per-body caches remain outside Git. To reuse them on another machine, set
`SIM2RIM_ASSETS_DIR` to a copy of the complete assets directory, including the checked-in
crowd and HDRIs.

The first bake uses MPFB's HumanService in Blender to fit eyebrows, eyelashes, hair,
eyes and shoes. The renderer can read the resulting `humans/v5x_*.npz` caches without
loading the extension. The `--no-mpfb` path uses the CC0 base mesh and target data
directly with fewer details. Simulation-only export works without Blender or MakeHuman.
