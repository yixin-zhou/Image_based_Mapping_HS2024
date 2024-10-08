import h5py
import numpy as np
import matplotlib.pyplot as plt


def calculate_pixel_percentiles(data:np.ndarrray, percentiles:list, axis=2, transpose=True):
    '''

    '''
    if len(data.shape) != 3:
        raise ValueError('The shape of input array should be width*height*time_channel.')
    pixel_percentiles = np.percentile(data, percentiles, axis=axis)
    if transpose:
        pixel_percentiles = np.transpose(pixel_percentiles, (1, axis, 0))
    
    return pixel_percentiles



