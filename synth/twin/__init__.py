"""The V4.1 generator: the realistic synthetic patients and their raw recordings that the tracker trains on.

    from synth.twin import engine, family, vsnet
    params, spec = family.draw(seed, base=vsnet.V41)     # patient `seed`'s anatomy, optics, blood and camera
    patient = engine.Patient(seed, params)                # its network, flow and scleral texture (minutes)

vsnet grows the anatomy (the earlier still-image generator, vesselscene, turned into a network of splines; Murray's
law at its junctions, murray), sparse and junctions draw thin vessels' red cells and the lumens where vessels meet,
acq is the acquisition measured on the reference recordings (motion and focus over time), video renders the frames
(gpucam: in torch, on the graphics card when there is one, else the processor) and rawcam writes them in the
recorder's format. V4.1 drew every fourth seed from vsnet.V41S and the others from vsnet.V41.
synth.oneeye lays a patient on its whole eye and records it through the slit lamp. Needs torch for rendering;
building a patient needs numpy, scipy, OpenCV and networkx.
"""
