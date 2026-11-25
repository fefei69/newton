# Box-box contacts collapse to one point at exactly symmetric placements

**Status:** worked around in the tests. Not a blocker. Repro: `repro_boxbox_symmetric_tie.py` in this folder.

## What happens

With MuJoCo contacts (`SolverMuJoCo`, MuJoCo Warp 4.0.1), a box resting flat on a small box normally gets
four contact points per pair. If the two boxes are axis-aligned and the offset between their centres has
exactly `|dx| == |dy|`, the pair gets a single contact point, and that point carries no force.

On the 4 x 4 taxel pad this means: a flat box centred exactly over the pad and exactly aligned with it
loads only eight taxels (0.625 N each for a 5 N box) and leaves the four corner taxels and the four centre
taxels at zero, because those eight have `|dx| == |dy|` relative to the box centre.

```
contacts per taxel       normal force per taxel [N]
 1 4 4 1                  0      0.6249 0.6249 0
 4 1 1 4                  0.6249 0      0      0.6249
 4 1 1 4                  0.6249 0      0      0.6249
 1 4 4 1                  0      0.6249 0.6249 0
```

The total force is still correct (5.0 N).

## How sensitive it is

Only the exact tie is affected. A 1 um offset or a 1 mrad yaw of the box gives four contacts on every
taxel and a uniform 0.3125 N per taxel. The demo never hits the tie in practice, because the arm never
places the peg with floating-point-exact symmetry.

## Workaround

`build_bench(..., box_yaw=0.05)` places the T3/T5 press box with a 0.05 rad yaw about the pad normal.
The box stays centred, so the load is still uniform.

## Separate, physical effect to keep in mind

The per-taxel split is very sensitive to where the load sits, and that part is physics, not a bug: the pad
is only 18.6 mm wide, so a 5 N load whose centre is 0.2 mm off the pad centre already tilts the split by
about +/-6.5 %, and 0.7 mm gives about +/-18 %. T3 asks for +/-15 %, so the test box has to be centred
within about 0.5 mm.
