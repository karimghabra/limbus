"""One eye at the slit lamp: a V4.1 patient (synth.twin) on its whole eye (synth.eye), recorded through the lamp's true
camera (synth.lamp) with exact 3D truth.

    from synth.gaze import patient
    from synth.oneeye import OneEye, fit_scale, Fixation, record, fixations
    eye = patient(564)                                   # the whole eye (minutes)
    oe = OneEye(564, eye, cache_dir=CACHE)               # the V4.1 patient on it (minutes once, then from CACHE)
    fit_scale(oe)                                        # its pressure drop scaled to V4.1's speeds
    for name, state, session in fixations.plan(oe):      # straight on, 4° steps, one oblique field
        record(oe, Fixation(state=state, session=session, seconds=0.5), OUT, f"burst_{name}")
    truth3d.write_legacy(f"{OUT}/burst_straight_truth3d")    # V4.1's truth files, for the tracker's data preparation

The parts: patch (the patient on the eye, its pressures from the eye's solve), scope (the recording), light (the
vessels' light law), truth3d (the exact truth and V4.1's truth layout), fixations (a patient's plan of fields). It needs
torch (synth.twin.gpucam): on a graphics card when there is one, on the processor otherwise.
docs/synthetic_conjunctiva_anatomy.md §13 and docs/slit_lamp_state.md describe it and its known faults.
"""
from .fixations import plan                                       # noqa: F401
from .light import Light                                          # noqa: F401
from .patch import EyePressures, OneEye, crop_network, fit_scale, v41_patient   # noqa: F401
from .scope import Fixation, Optics3D, record                     # noqa: F401
from . import fixations, light, truth3d                           # noqa: F401
