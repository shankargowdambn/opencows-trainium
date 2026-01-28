import numpy as np

def blur_score(img):
    return np.var(img)
