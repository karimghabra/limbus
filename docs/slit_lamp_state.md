# The slit-lamp state

One JSON file (`synth.lamp.State`) holds everything that sets the view of the synthetic eye:
- where the patient's eye points and sits;
- where the microscope (and its camera) stands, where it focuses and how much it magnifies;
- where the light arm stands.

The same file always gives the same view: `synth.lamp.solve` and `synth.lamp.preview` are deterministic.
Three things read it:
- `synth.gaze.SlitLamp(eye, state=...)` records bursts of the whole eye;
- `synth.oneeye.record(oe, Fixation(state=...), ...)` records the V4.1 patient on it. The eye's measured fixational
  movements and focus wander are added on top, from the fixation's `session` seed;
- `synth.eyeview.write_viewer(eye, path, state=...)` shows the camera's field on the 3D page.

The code owns the anatomy, the blood flow, the optics and the truth. A front end only edits the state and shows what
comes back.

```
python -m synth.lamp STATE.json OUT_PREFIX            # -> OUT_PREFIX.json (the solution), OUT_PREFIX.png (a preview)
```

## Frames and handedness

Each frame is right-handed with +y up. Lengths in the state are in mm and angles in degrees.

| frame | origin | +x | +y | +z |
|---|---|---|---|---|
| **lab** (the head at the chin rest) | the eye's centre at rest | towards the examined eye's temporal side (a left eye: the patient's left, the examiner's right) | up | out of the face, towards the microscope |
| **eye** (fixed to the globe; `synth.eye`) | the globe's centre | temporal | superior | out through the cornea |
| **camera** | the camera's reference point C (the entrance pupil) | image right (columns grow) | image down (rows grow) | the axis, from the camera towards the eye |

- A lab point is `p_lab = G p_eye + h`, where G is the gaze rotation and h the eye's centre (the head offset).
- Pixel (0, 0) is the top-left corner of the top-left pixel; the image centre is at (W/2, H/2). synth's own frames put
  row 0 at the bottom (`origin="lower"`): there, camera row = H − synth row (`synth.lamp.FieldView`).
- glTF uses the eye frame unchanged (right-handed, +Y up, metres). Unity is left-handed, so its glTF importer mirrors
  one axis (usually x) when it loads the file. Convert lab or eye vectors the same way: (x, y, z) → (−x, y, z).

## Fields

| field | unit | meaning |
|---|---|---|
| `schema` | | `"limbus-slitlamp-state/1"`; another schema, or an unknown field, is refused |
| `seed` | | the synthetic patient: its whole eye (`synth.gaze.patient(seed)`) and its V4.1 patch |
| `gaze_deg` | deg (h, v) | where the eye looks, from the primary position by Listing's law. h + temporal, v + up |
| `torsion_deg` | deg | an extra roll about the line of sight on top of Listing's law, + counter-clockwise as the microscope sees it |
| `head_offset_mm` | mm (x, y, z) lab | the eye's centre, measured from its rest position |
| `lamp_yaw_deg` | deg | where the microscope stands about the vertical through the eye's centre: + on the temporal (+x) side. The axis looks back towards the eye |
| `lamp_pitch_deg` | deg | + raised above the eye, looking down |
| `joystick_mm` | mm (right, up) | the microscope moved across its own axis: + image right, + image up |
| `focus_travel_mm` | mm | the microscope moved along its axis, + towards the eye. At 0 the focal plane touches the globe at rest where the unmoved axis meets it |
| `working_distance_mm` | mm | from C to the focal plane (100, `anatomy.Instrument`). Only the perspective projection uses it |
| `magnification` | × | µm per pixel = 52.16 / magnification (16× gives 3.26 µm/px, the ruler's scale; V4.1's 10×/25×/40× levels agree) |
| `sensor_px` | px (columns, rows) | the camera's region of interest (the recordings' strip: 1920 × 632) |
| `projection` | | `"telecentric"` (assumed) or `"perspective"` (centre at C) |
| `image_roll_deg` | deg | the camera turned about its axis, + clockwise in the image |
| `light_yaw_deg`, `light_pitch_deg` | deg | where the light arm's housing stands, by the same convention as the microscope (default 30° nasal). The beam pivots about the microscope's focal point, as on a slit lamp |
| `beam_width_mm`, `beam_height_mm` | mm | the slit's width (across) and height (along), measured across the beam |
| `beam_rotation_deg` | deg | the slit turned about the beam (0: the slit's height is vertical) |
| `beam_brightness` | relative | 1 is the recordings' exposure level where the axis meets the tissue |
| `diffuser` | bool | true: diffuse illumination, as in the recordings; the slit's footprint is ignored |
| `ambient` | share | light outside the slit, as a share of the beam's |

The fixed choices behind these fields:
- **No refocusing.** Neither the joystick nor the head offset refocuses. Moving the joystick sideways leaves the focal
  plane in front of the tissue by the sphere's sag (about 160 µm for 2 mm), as on the instrument. To set the focus as
  an operator would, call `synth.lamp.autofocus(state, depth_um)`. It puts the focal plane `depth_um` below the
  surface, along the normal, where the axis meets the tissue.
- **The nearest point can lie anywhere.** The globe's nearest point to the camera can fall anywhere in the field or
  outside it. Focus blur follows each pixel's true axial distance from the focal plane. With the joystick 2 mm down,
  for example, the top of the field is nearest.
- **A flat focal surface.** The focal surface is a plane perpendicular to the axis; field curvature is not modelled.
- **What the light arm does in the renderers.** It sets only the direction of the light's way in. In
  `synth.oneeye.light`, the halo of a vessel's shadow on the light's way in moves along the beam. The beam's footprint,
  the slit's section, shadows and glare are not rendered. `solve` and `preview` shade the field by the beam's
  footprint and Lambert's cosine, for orientation only.

## What comes out (`synth.lamp.solve` → JSON, schema `"limbus-slitlamp-solution/1"`)

| key | contents |
|---|---|
| `camera` | `position_mm` C, `axis` a, `right` r, `down` d (lab), `lab_to_camera` (rows r, d, a), `focal_plane_axial_mm`, `field_mm` |
| `eye` | `centre_mm` h, `rotation_eye_to_lab` G (3 × 3, rows), `line_of_sight` |
| `axis_hit` | where the axis meets the globe: lab and eye mm, pixel, `incidence_deg`, the focal plane's depth below the surface there (along the normal and along the axis) |
| `nearest_point` | the globe's nearest point to the camera (telecentric: the point whose normal points at the camera). Lab and eye mm, pixel (it can lie outside the sensor), `in_field`, how far it lies in front of the focal plane |
| `focal_surface` | the focal plane (point and normal), and the circle where it cuts the globe. On that circle the surface is in focus |
| `maps` | on a 16 px grid: the surface's defocus (µm; + behind the focal plane), the incidence, the light, and whether each ray hits the globe. A vessel at depth z adds z / cos(incidence) of defocus |
| `field_summary` | the range of surface defocus, the share of the field nearer than its centre, and the share of rays that miss the globe |
| `beam` | the pivot, the beam's direction, the slit's axes |
| `lids_mm` | the lid margins' heights at the fissure's middle (when the lids are given) |

`synth.lamp.preview(state, Scene.from_eye(eye))` draws a quick frame of the sensor at half scale. It shows every
vessel centreline at its calibre and blur (depth of field along the axis plus the tissue's scatter), the beam's light
and the lids. It is not the renderer: it has no red cells, texture, noise or motion smear. A frame takes about a second
on the processor.

## Example

The microscope swung 30° temporal and lowered 2 mm, the patient looking 35° nasal and 4° down, focused 150 µm below
the surface on the axis:

```python
from synth import lamp
st = lamp.autofocus(lamp.State(seed=564, gaze_deg=(-35.0, -4.0), lamp_yaw_deg=30.0, joystick_mm=(0.0, -2.0)), 150.0)
st.save("oblique.json")
```

The view is oblique (9.4° at the axis) and the globe's nearest point lies about 300 px above the top edge of the
field. `synth.oneeye.fixations.plan` draws such states for one patient: one straight on, small steps, one oblique.
