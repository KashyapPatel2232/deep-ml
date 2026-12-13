import numpy as np
def fix(photo):
    # photo: the camera's photo, a numpy array of shape (13, 16, 3): each pixel's red, green and blue, from 0 to 255
    # photo[y, x] is one pixel, photo[:, :, 0] all the reds
    # return the photo with the light's colour taken out, as bright as it was, the same shape
    photo = np.asarray(photo)
    channel_means= photo.mean(axis = (0,1))
    overall_mean = channel_means.mean()
    return photo * (overall_mean / channel_means)
