#!/usr/bin/env python3

import ants
import os

epi_spacing = [2, 2, 2]
direction = [[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]]

data_dir = 'Data'
standard_path = os.path.join(data_dir, 'standardImage', 'MNI152_T1_2mm.nii.gz')
mask_path = os.path.join(data_dir, 'mask', 'visual_motor_parcellation.nii.gz')

standard_out = os.path.join(data_dir, 'standardImage', 'MNI152_T1_2mm_reoriented.nii.gz')
mask_out = os.path.join(data_dir, 'mask', 'visual_motor_parcellation_reoriented.nii.gz')

print(f"Loading standard: {standard_path}")
standard_img = ants.image_read(standard_path)
print(f"  Original direction:\n{standard_img.direction}")
print(f"  Original spacing: {standard_img.spacing}")

standard_reoriented = ants.from_numpy(
    standard_img.numpy(),
    spacing=list(standard_img.spacing),
    direction=direction
)
ants.image_write(standard_reoriented, standard_out)
print(f"  Saved reoriented standard: {standard_out}")

print(f"\nLoading mask: {mask_path}")
mask_img = ants.image_read(mask_path)
print(f"  Original direction:\n{mask_img.direction}")
print(f"  Original spacing: {mask_img.spacing}")

mask_reoriented = ants.from_numpy(
    mask_img.numpy(),
    spacing=list(mask_img.spacing),
    direction=direction
)
ants.image_write(mask_reoriented, mask_out)
print(f"  Saved reoriented mask: {mask_out}")

print("\nDone! Update your Data folders to use the _reoriented files.")
print(f"New direction applied:\n{direction}")
