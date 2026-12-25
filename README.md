# LoveLive Semibots

A **R.E.P.O.** mod that swaps your player model for one of the 18 Love Live! idols
of **µ's** and **Aqours**, each with her own nesoberi.

[Get the mod](https://thunderstore.io/c/repo/p/magnetictoday939/LoveLiveSemibots/) · [Features](#features) · [What's here](#whats-here) · [Report a bug](../../issues)

By kururin625 on GitHub · magnetictoday939 on Thunderstore

<a id="install"></a>

## Get the mod on Thunderstore

> [!IMPORTANT]
> **The mod is only available on Thunderstore:
> [magnetictoday939/LoveLiveSemibots](https://thunderstore.io/c/repo/p/magnetictoday939/LoveLiveSemibots/).**
>
> This repository has **no downloads and no releases**. It holds tools only, and
> the idol models aren't in it. To play, get the mod from Thunderstore.

Install it with a mod manager:

1. Install [**r2modman**](https://github.com/ebkr/r2modmanPlus) or the
   **Thunderstore Mod Manager**, and pick **R.E.P.O.** as the game.
2. Search for **LoveLiveSemibots** (by magnetictoday939) and press **Download**.
   The manager installs BepInEx for you as well.
3. Start the game with **Start modded**, then press **Change Idol** in the main
   menu, the lobby or the pause menu.

Everyone who should see the idols needs the mod. Players without it see a normal
semibot and aren't affected.

<a id="features"></a>

## What it does

- **Play as an idol**: your semibot becomes the idol you pick. Change her any
  time from the main menu, the lobby or the pause menu.
- **She's alive**: her eyes follow what you look at, she blinks, and her mouth
  moves when you talk.
- **Six expressions** on the expression keys and the expression wheel.
- **Busy hands**: her arms and hands follow the grab beam, the flashlight and
  the map.
- **Hair and skirt physics.**
- **Nesoberi form**: when you crawl, tumble or die she turns into her nesoberi,
  in the same outfit. It flails while tumbling, nods with where you look, blinks,
  talks and shows your expression. Your Tumble Wings show on its back while you
  fly. When you die, the nesoberi lies there with dizzy swirl eyes.
- Your idol and outfit are **remembered** after a restart or an update.

### Idols and outfits

**µ's**: Honoka, Eli, Kotori, Umi, Rin, Maki, Nozomi, Hanayo, Nico

Otonokizaka Winter Uniform · Bokura wa Ima no Naka de · Snow Halation ·
It's our miraculous time · Bokura no LIVE Kimi to no LIFE · Dancing stars on me!

**Aqours**: Chika, Riko, Kanan, Dia, You, Yoshiko, Hanamaru, Mari, Ruby

Uranohoshi Winter Uniform · Aozora Jumping Heart · HAPPY PARTY TRAIN ·
Mirai no Bokura wa Shitteru yo · WATER BLUE NEW WORLD · Thank you, FRIENDS!! ·
Brightest Melody

Every outfit has its matching nesoberi.

### Together with Umamusume Semibots

The mod works on its own, and it can also be installed next to
[Umamusume Semibots](https://thunderstore.io/c/repo/p/GoblinKingShmee/UmamusumeSemibots/)
by GoblinKingShmee:

- The **Change Uma / Idol** page gets an **IDOLS / UMAS** button that switches
  between the two rosters.
- A player is either an idol or an Umamusume: picking one sets the other to None.
- Players with only one of the two mods simply don't see the other mod's models.

It still conflicts with other mods that replace the player model.

### Settings

`BepInEx/config/kururin625.LoveLiveSemibots.cfg`

- **EnableIdolForLocalPlayer**: off means you stay a semibot but still see the
  others as idols.
- **Disable Physics**: turns the cloth physics off, except for hair.

## Bugs and glitches

Found a bug or a glitch? Please open an issue here on GitHub, in
[**Issues**](../../issues). Say which idol and outfit you were using, what you
were doing, and whether Umamusume Semibots or other mods were installed. A
screenshot or your `BepInEx/LogOutput.log` helps a lot.

<a id="whats-here"></a>

## What's in this repository

> [!NOTE]
> This repository holds **tools only**: the converters that turn model files into
> the Unity project's import format and build the nesoberi parts, plus the Unity
> editor importer. The idol models, textures, motions and nesoberis are **not** in
> it, and neither is the built asset bundle. The tools only work on model files you
> already have on your own computer. The plugin's source code isn't published here.

| Folder | What's inside |
| --- | --- |
| `tools/` | Python and shell tools: convert PMX models for Unity (`convert.py`, `pmx.py`), make the nesoberi parts (`puchi_plush.py`, `plush_*.py`), the chibi experiments (`chibi*`, `blender_chibi.py`, `chibi3d/`), previews and renders |
| `unity/` | The editor importer (`Assets/Editor/LLImport.cs`) and the nesoberi shaders of the Unity 2022.3.62f3 project |
| `docs/chibi/` | Notes and scripts from the chibi experiments |

Python 3 with numpy, scipy and Pillow; some nesoberi tools run inside Blender 4.2.
The scripts expect the folder layout of the author's machine (paths under
`~/.cache/repo-lovelive`), so expect to adjust them.

## Credits and disclaimer

- The mod is built on **Umamusume Semibots** by **GoblinKingShmee**. Its code
  is not part of this repository.
- Toon shader and jiggle physics by **KinkyDeathMagic**.
- This is a fan project. It isn't affiliated with or endorsed by the rights
  holders of Love Live!, R.E.P.O. or any other game. This repository contains no
  game files, no models and no artwork from any game.
- **Rights holders:** if you believe something here infringes your rights,
  please open an issue or contact kururin625 through GitHub and it will be
  removed promptly.

Made by kururin625.
