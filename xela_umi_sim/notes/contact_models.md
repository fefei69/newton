# Contact model study: MuJoCo contacts, Newton contacts, hydroelastic

2026-12-04. Question: would hydroelastic contact make the simulated pad behave more like a soft tactile skin?
Short answer: **mixed, and not decided.** Hydroelastic gave readings that follow the covered area and a skin
about 6 times softer, but it adds shear noise, misses the 0.5 mm softness target, gets slow when made softer
and needs a GPU. Newton contacts without hydroelastic reach the softness target on the CPU, but only on the
bench so far. The default (`contact.model = "mujoco"`) is unchanged and is still the only validated model.

## What was compared

`contact.model` selects the contact model (`config.py`):

| Model | Contacts found by | Stiffness given as |
|---|---|---|
| `"mujoco"` (default) | MuJoCo | raw `solref`/`solimp` per material |
| `"newton"` | Newton's collision pipeline | N/m per contact point, plus a separate friction gain |
| `"hydroelastic"` | Newton's pipeline, pressure-field contact between skin and parts | pressure per metre of depth, N/m^3 |

Hydroelastic was tried in two forms: with the 16 taxel boxes as 16 hydroelastic shapes (the existing pad), and
with the skin as **one continuous slab** whose contact forces are binned into the 4 x 4 cells by position
(`notes/hydro_slab_study.py`).

All runs use the bare-fingertip bench of T3: a flat 5 N box on the pad, MuJoCo solver, 1 ms steps. The box is
lowered gently (its weight is released over 1 s), see "Solver behaviour" below. `contact_study.py` runs the
checks; CPU runs on the 2-core node, GPU runs in one Slurm job on an NVIDIA L40S.

Checks: **sink** is how far the box settles into the skin (the handover's softness target is about 0.5 mm).
**Half cover** uses a narrower box whose edges run through the middle of the two outer taxel columns; an
elastic skin loads a half-covered taxel half as much as a covered one. **Tilt** adds a 0.01 N m torque; an
elastic skin answers with a pressure that grows linearly across the pad, and the value is the measured slope
over that ideal slope.

## Results

| | `mujoco` | `newton` | hydroelastic, 16 taxel shapes | hydroelastic, one slab, binned |
|---|---|---|---|---|
| Settings | defaults | impedance 0.5, `skin_ke` 130, `skin_kd` 23 | `skin_kh` 1e8, impedance 0.5 | `kh` 1e8, impedance 0.5, every surface triangle kept |
| Sum of z under 5 N | 5.0000 | 5.0000 | 5.0000 | 5.0000 |
| Taxel readings, flat press (ideal 0.3125) | 0.3125 | 0.3122 to 0.3126 | 0.293 to 0.332 | 0.311 to 0.314 |
| Sink [mm] | 0.027 | 0.60 | 0.17 | 0.15 |
| Half cover, outer / inner (ideal 0.5) | 1.00 | 0.69 | not settled, no valid number (see below) | 0.45 |
| Tilt slope (ideal 1) | 0.85 | 0.82 | 0.80 | 1.00 |
| Shear under a 2 N push | 2.000 | 2.001 | 1.97 | 1.99 |
| Shear reading at rest [N] | 0.000 | 0.000 | 0.10 | up to 0.04 |
| Creep under the push [mm/s] | 0.013 | 0.004 | 0.0002 | 0.048 |
| Contacts for the one pad | 65 | 68 | 1252 | 2048 |
| Runs on the CPU | yes | yes | no | no |

Under the tilt torque the `newton` sum of z drops to 4.90 N; with a 0.6 mm sink the tilted box probably reaches
the plate behind the 1 mm taxels (not checked).

**The half-cover runs with 16 hydroelastic taxel shapes are not valid.** They read between 0.80 and 2.8, but
the box had sunk only 0.04 to 0.16 mm, less than the 0.17 mm of the flat press, although it rests on less
area. A settled run sinks deeper in proportion (the slab did: 0.151 to 0.201 mm, a factor of 16/12), so these
runs were still moving when they were read. The only settled evidence for that form is the grasp run below.

Softer hydroelastic settings:

- **16 taxel shapes, `skin_kh` 3e7:** the box sank through the skin or was thrown off, in every variant tried.
- **Slab, every triangle, `kh` 5e7:** flat press fine (sink 0.30 mm), but the half-cover ratio read 1.16 after
  1.5 s and 0.82 after 6 s, still moving toward its final value.
- **Slab, every triangle, `kh` 3e7:** flat press reaches the 0.5 mm target (sink 0.52 mm after 6 s), but the
  half-cover ratio was 1.64 after 6 s. The softer the skin, the longer it takes to settle: seconds.
- **Slab with the default contact reduction** (about 118 contacts): a flat press read 0.24 to 0.42 N per cell
  and half cover 0.85. The reduced contacts are a physics representation, not a pressure image, so binning
  them does not give taxel readings.

Grasp, lift and 3 s hold with the arm (one run each, CUDA):

| | `newton` (settings above) | hydroelastic, 16 taxel shapes, `skin_kh` 2e8 |
|---|---|---|
| Peg held | yes, slip 0.05 mm | yes, slip 0.06 mm |
| Grip force (target 10 N) | **7.0 N**; the close and settle checks fail | 9.95 N |
| Indentation per pad | **1.12 mm**, more than the 1 mm taxel layer | 0.27 mm |
| Shear along gravity (half weight 1.47 N) | 1.38 N | 1.65 N, plus 0.2 N across |
| Partly covered taxel row / covered rows | equal | 0.65 (the row is nominally 67 % covered) |

## What this says

1. **Hydroelastic on the existing 16-box pad: promising on coverage, with costs.** It is about 6 times softer
   than the default. In the one grasp run the partly covered taxel row read 0.65 of the covered rows against a
   nominal coverage of 0.67, with no new readout; the bench runs meant to test this had not settled and say
   nothing. Against it: the shear picks up noise (0.1 N at rest, 12 % high in the hold, 0.2 N across), settings
   soft enough for the 0.5 mm target failed, and it needs a GPU.
2. **Hydroelastic as one slab with every triangle kept does what was hoped**, at `kh` 1e8: half-covered cells
   read 0.45, the tilt response is exactly linear, the flat press is even to 0.5 %. The cost: a new readout
   (binning contact forces by position, which exists only in the study script), a GPU, about 2000 contacts per
   pad, and a skin that is only 5 times softer than today's. It was not tried in the grasp or the demo.
3. **The softness target may not need hydroelastic, but that is a lead, not a result.** Newton contacts with
   gains in force units reach 0.6 mm on the bench, on the CPU, with every other bench number as good as the
   default. In the grasp that setting failed two phase checks: it is too soft for a 1 mm taxel layer and the
   grip servo stops at 7 N. It needs a stiffer setting or a thicker layer and the controller retuned, and its
   response to a touch-down transient, which the tactile stop relies on, was never measured.
4. **The tilt response was never the problem.** All models answer a torque with a nearly linear pressure
   gradient (0.80 to 1.00 of the ideal), including the default. So the uniform rows at edge contact in the demo
   are not a pad-model defect. My reading, not verified, is that in the grasp the two pads balance that moment
   with unequal friction instead of a pressure gradient.

## Solver behaviour that drove the results

A soft MuJoCo contact does not act like a spring on a mass. It answers on a time constant set by its `solref`,
whatever the mass behind it, and a softer contact in force units means a longer time constant. Consequences
seen here:

- With impedance 0.95 and soft gains, the 5 N box bounced on the skin for seconds, its reading swinging by
  about 2 N.
- A box dropped from 0.1 mm (about 44 mm/s at touch-down) travelled a millimetre or more before the contact
  answered, through the 1 mm taxel layer. Hence the gentle loading in every check.
- Lower impedance makes the response faster for the same softness. 0.5 worked. 0.3 with my first gains made
  the box rock; 0.2 with hydroelastic threw it off.
- Hydroelastic splits a patch into many contacts, each with a small stiffness, so it is the slowest: seconds
  for a soft skin.

Three set-up problems, in case this is repeated: the default `nconmax` of 600 silently drops hydroelastic
contacts (a 16-taxel pad makes 700 to 1250); the collision pipeline's own contact buffer needs
`rigid_contact_max` raised when the reduction is off; and a 1 mm taxel box can only be pressed 0.5 mm deep,
because its pressure field falls again beyond the mid-plane.

## Limits of this study

One afternoon, one GPU job (44 minutes), one bench object, mostly one run per setting. The two new models are
untuned beyond what is listed. Nothing here was compared with the real uSPa44; without presses on the real pad
(flat, on an edge, half covering a taxel) there is no way to say which model is closer.

`notes/hydro_slab_study.py` is a cleaned copy of the script that produced the slab numbers. The cleaned copy
was checked on the CPU node only up to the point where it needs CUDA; it has not been re-run on a GPU.

## Reproduce

```bash
python xela_umi_sim/contact_study.py --model mujoco --device cpu
python xela_umi_sim/contact_study.py --model newton --device cpu \
    --cfg contact.force_impedance=0.5 --cfg contact.skin_ke=130.0 --cfg contact.skin_kd=23.0
python xela_umi_sim/contact_study.py --model hydroelastic --device cuda:0 \
    --cfg contact.nconmax=3000 --cfg contact.njmax=12000 \
    --cfg contact.force_impedance=0.5 --cfg contact.skin_kh=1.0e8
python xela_umi_sim/notes/hydro_slab_study.py reduce=False ncon=6000 res=32 torque=0.01 push=2.0
python xela_umi_sim/notes/hydro_slab_study.py reduce=False ncon=6000 res=32 half_x=0.00705
```
