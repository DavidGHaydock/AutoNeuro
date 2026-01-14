import numpy as np
import matplotlib.pyplot as plt
import ants


scan=np.zeros([106,106,48])

reindex = np.asarray([31,11,39,19,47,27,7,35,15,43,23,3,30,10,38,18,46,26,6,34,14,42,22,2,29,9,37,17,45,25,5,33,13,41,21,1,28,8,36,16,44,24,4,32,12,40,20,0])


for i in np.arange(48):

    #scan[:,:,reindex[i]] = np.load(f'/Users/autoneuro/Desktop/gadgetron_out_test/slice_in_10_{i}.npy', allow_pickle=True)
    scan[:,:,i] = np.load(f'/Users/autoneuro/Desktop/gadgetron_out_test/slice_in_10_{i}.npy', allow_pickle=True)


scan = scan[:, :, reindex]




#
# plt.imshow(scan[:, 34, :])

initial_volume = ants.from_numpy(scan, spacing=[2,2,2], direction=[[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])

#ants.plot(initial_volume)

standard = ants.image_read('/Users/autoneuro/Desktop/AutoNeuro_from_github/Data/standardImage/MNI152_T1_2mm.nii.gz')
#ants.plot(standard)

deform_reg = ants.registration(
    fixed=initial_volume,
    moving=standard,
    type_of_transform='SyNRA'
)

stand_warped = deform_reg['warpedmovout']


#stand_warped.plot(overlay=initial_volume, overlay_alpha=0.3)
mask_img = ants.image_read('/Users/autoneuro/Desktop/AutoNeuro_from_github/Data/mask/visual_motor_two_region_atlas.nii.gz')

mask_img = ants.resample_image(mask_img, [2,2,2])

mask_warped = ants.apply_transforms(
                    fixed=initial_volume,
                    moving=mask_img,
                    transformlist=deform_reg['fwdtransforms']
                )

initial_volume.plot(overlay=mask_warped)

#standard.plot(overlay=mask_img)


print(scan.shape)