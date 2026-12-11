Vendored from mujoco_menagerie `franka_emika_panda` at commit
1b86ece576591213e2b666ebf59508454200ca97 (Apache-2.0, see LICENSE).

Modifications for RAISE'26:
- `mjx_panda.xml`: `meshdir` changed from `assets` to `franka_emika_panda/assets` so the model can
  be included from `raise26_challenge/scenes/*.xml`.

Vendored so the kit does not clone the full menagerie (~9 min) on first load.
- `mjx_panda.xml`: removed the `top` trackcom light so all lighting is defined (and randomised)
  in the RAISE'26 scene file.
