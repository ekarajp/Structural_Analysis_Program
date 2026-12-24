# Springs to the ground

Define > Spring Properties (24 Dec 2026, schema 2.22).  Code: `model/springs.py` (definitions, checks), `mesh/supports.py`
(onto the mesh), `engine/springs.py` (forces, one-way laws, links), `app/spring_dialogs.py` (windows).  Tests:
`tests/unit/test_springs_engine.py`, `test_springs_model.py`, `test_springs_windows_gui.py`.

## What is defined

| Kind | Axes | Values | Assigned with |
|---|---|---|---|
| Point spring | global X Y Z (not the joint's local axes) | 3 stiffnesses F/L, 3 rotational F·L/rad, any number of links to the ground | Assign > Joint > Springs |
| Line spring | the frame's 1 2 3 | F/L per length ×3 and F·L/rad per length about 1, or a link property; local 2 and 3 each both ways / compression only / tension only | Assign > Frame > Line Springs |
| Area spring | the shell's 1 2 3 | F/L per area ×3, or a link property; local 3 both ways / compression only / tension only | Assign > Slab / Wall > Area Springs |
| Link property | the link's 1 2 3 | six directions, each inactive, linear (coupled 6×6 K and C possible), fixed, gap, hook, multilinear elastic / plastic, Wen, elastic-plastic or damper; mass, weight; the length and the area its values are given for | named by the three above |
| Soil profile | - | layers: top, unit weight, G, Poisson's ratio, cohesion, friction angle, Vs; G reduction factor, damping ratio | data only |

**Values are in Define only; Assign chooses a property** (owner's decision, 24 Dec 2026).  Values that joints and shells of older
files and imports hold themselves become properties when the program opens the file (`own_values_to_properties`; not in scripts): one for all the
objects with the same values, one with both where there was a property too; the message window says which.  The springs and the
results are the same.  Left on the object, said: values along the turned axes of a joint, a modulus beside a link or a one-way
spring, more than 100 different values, and line springs of frames (`Frame.foundation`: in the member's own stiffness, not at
its joints).  Assign names those and keeps them unless unticked; with a property as well both act.  Scripts may still give
`Point.springs`, `Frame.foundation`, `Area.spring`.

Isolated column footings are not here: a module of their own (owner's decision).

## Rules

* **Share.**  A line / area spring acts at the joints of the mesh, each with its tributary length / area: the total does not
  depend on the mesh.  A link property on a line acts at each joint with (tributary length / reference length) times its
  values: stiffness, damping, forces of its curve, mass and weight; its deformations (opening, yield) are not scaled.
* **Mesh.**  A frame on a line spring is divided so that a piece is no longer than λ/8, λ = (4EI/k)^¼, nor than 0.5 m (4 to
  200 pieces).  With auto mesh off, or on a null line without joints, only the ends hold: a warning.
* **One-way.**  Compression only: force only while the object moves towards − of the local axis; tension only: towards +.
  The law is F = k·min(d, 0) or k·max(d, 0), without memory: it closes again where it opened.
* **Ground displacement** of a joint moves the ground end of the joint's own springs, links and point spring property; not the
  soil along a frame or under a shell.  Linear static cases only, as before.
* **Axis 1 of a link at a joint** goes along the direction chosen; axis 2 at 0° points up, or along +X when axis 1 is
  vertical; the angle, in degrees, turns it about +1 by the right-hand rule.
* **Fixed** holds the direction (a restraint of the joint, in its own axes when inclined); **inactive** leaves it free;
  **K = 0** leaves it free and keeps the direction in the results.  Fixed directions that cannot be made one set of joint axes
  are refused (FIXED_LINK_AXES).
* **Cases.**  One-way, multilinear and yielding laws act in Nonlinear Static and nonlinear Direct Integration.  Linear cases
  take them both ways with their linear stiffness - said by Check Model before a run, and after it with the number of joints
  pulled the way they cannot act.  FNA with such springs is refused (SPRING_CASE).  Damping of links acts in Direct
  Integration only.
* **Results.**  Results panel > Spring forces (every joint) and Spring totals (every object).  F, M: the force of the ground
  on the object, so + along 3 of a mat is the soil pushing up; Pressure = F3 / area; U, R: the movement of the object from the
  ground.  With a combination: as every other table.
* **G and Vs.**  G = (γ/g)·Vs², g = 9.80665 m/s², on request (two buttons), and a warning when the two given differ by more
  than 5 %.  Nothing else is worked out from a soil profile.

## Not here

Springs and dashpots from soil and footing sizes (no verified formula to go by), area springs based on a soil profile, link
P-Delta parameters, shear distance, rotational inertia and acceptance criteria, isolator and friction link types.  Springs read
from ETABS / SAP2000 / SAFE files: linear values on the objects as before; a one-way option is told as imported linear.
