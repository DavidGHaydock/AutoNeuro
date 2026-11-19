#!/usr/bin/env python3
"""
Script to create combined masks from individual motor and visual cortex masks.
Creates both a parcellation version (motor=1, visual=2) and a binary version.
"""

import nibabel as nib
import numpy as np
import os
import argparse


def create_combined_masks(data_dir):
    """
    Create combined masks from motor and visual cortex masks.

    Args:
        data_dir: Path to the Data directory containing masks/ and mask/ folders
    """

    # Paths
    motor_path = os.path.join(data_dir, 'masks', 'v5-topics-50_17_motor_cortex_hand_association-test_z_FDR_0.01.nii.gz')
    visual_path = os.path.join(data_dir, 'masks', 'v5-topics-50_42_visual_cortex_sensory_association-test_z_FDR_0.01.nii.gz')
    output_dir = os.path.join(data_dir, 'mask')

    # Load the two masks
    print(f"Loading motor mask: {motor_path}")
    motor = nib.load(motor_path)
    print(f"Loading visual mask: {visual_path}")
    visual = nib.load(visual_path)

    motor_data = motor.get_fdata()
    visual_data = visual.get_fdata()

    print(f"\nMotor shape: {motor_data.shape}")
    print(f"Visual shape: {visual_data.shape}")
    print(f"Motor voxels: {np.sum(motor_data > 0)}")
    print(f"Visual voxels: {np.sum(visual_data > 0)}")

    # Check overlap
    overlap = np.sum((motor_data > 0) & (visual_data > 0))
    print(f"Overlap voxels: {overlap}")

    # --- Parcellation mask (motor=1, visual=2) ---
    parcellation = np.zeros_like(motor_data)
    parcellation[motor_data > 0] = 1
    parcellation[visual_data > 0] = 2

    parcellation_path = os.path.join(output_dir, 'visual_motor_parcellation.nii.gz')
    parcellation_img = nib.Nifti1Image(parcellation.astype(np.int16), motor.affine, motor.header)
    nib.save(parcellation_img, parcellation_path)
    print(f"\nSaved parcellation mask: {parcellation_path}")
    print(f"  Labels: {np.unique(parcellation)}")

    # --- Binary mask (any region = 1) ---
    binary = np.zeros_like(motor_data)
    binary[(motor_data > 0) | (visual_data > 0)] = 1

    binary_path = os.path.join(output_dir, 'visual_motor_binary.nii.gz')
    binary_img = nib.Nifti1Image(binary.astype(np.int16), motor.affine, motor.header)
    nib.save(binary_img, binary_path)
    print(f"Saved binary mask: {binary_path}")
    print(f"  Total voxels in mask: {int(np.sum(binary))}")

    print("\nDone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create combined motor/visual masks")
    parser.add_argument("--data-dir", type=str, default="Data",
                        help="Path to Data directory (default: Data)")
    args = parser.parse_args()

    create_combined_masks(args.data_dir)
