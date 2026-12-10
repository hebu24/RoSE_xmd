"""Equivalent axis-angle branches selected from previous observed orientation."""
import numpy as np


def unwrap_near(value, previous):
    value=np.asarray(value,dtype=np.float64);previous=np.asarray(previous,dtype=np.float64)
    angle=np.linalg.norm(value)
    axis=value/angle if angle>1e-8 else previous/max(np.linalg.norm(previous),1e-8)
    center=int(round(np.linalg.norm(previous)/(2*np.pi)))
    branches=np.arange(-center-2,center+3)
    candidates=value+2*np.pi*branches[:,None]*axis
    return candidates[np.linalg.norm(candidates-previous,axis=1).argmin()].astype(np.float32)


def unwrap_sequence(values):
    out=np.asarray(values,dtype=np.float32).copy()
    for i in range(1,len(out)):out[i]=unwrap_near(out[i],out[i-1])
    return out
