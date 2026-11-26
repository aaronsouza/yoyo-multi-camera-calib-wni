"""groundmap: map several CCTV views onto one planar ground coordinate system.

Planar-homography pipeline: lens distortion (division model) -> pairwise
homographies -> joint planar bundle adjustment -> metric rectification ->
optional scale -> validation.  See README.md.
"""
__version__ = "0.1.0"
