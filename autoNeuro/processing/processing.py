#!/usr/bin/env python3
"""
Preprocessing module.
Contains a base Preprocessor class and subclasses for different modalities.
For example, FMRIProcessor implements fMRI-specific initialisation (registration, masking)
and preprocessing, while EEGProcessor can implement EEG-specific routines.
"""

import os
import glob
import numpy as np
import ants
from typing import Tuple
import nibabel as nib
from nilearn import plotting
from nilearn.masking import compute_epi_mask
import scipy.ndimage as ndi

from utils.error_handling import ErrorHandler


class Preprocessor:
    """
    Preprocessor requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """
    def __init__(self, logger, experiment_manager=None):
        if experiment_manager is not None:
            self.logger = experiment_manager.setup_logging_for_component("Preprocessor")
        else:
            self.logger = logger
        self.error_handler = ErrorHandler(self.logger)

    def initialise(self, data: np.ndarray, base_dir: str, **kwargs) -> Tuple[np.ndarray, dict]:
        raise NotImplementedError
    
    def preprocess(self, data: np.ndarray, preproc_state: dict) -> np.ndarray:
        raise NotImplementedError

    def _log_info(self, message: str) -> None:
        """Safe logging helper"""
        if self.logger:
            self.logger.info(message)

    def _log_debug(self, message: str) -> None:
        """Safe debug logging helper"""
        if self.logger:
            self.logger.debug(message)


class FMRIProcessor(Preprocessor):
    
    def __init__(self, logger=None, bandpass_window_size: int = 0):
        super().__init__(logger)
        self.bandpass_window_size = bandpass_window_size
        self._registered_buffer = []  # internal state, never leaves the process

    # -------------------------------------------------------------------------
    # INITIALISATION (first volume)
    # -------------------------------------------------------------------------
    def initialise(self, brain: np.ndarray, base_dir: str, experiment_folder=None) -> Tuple[np.ndarray, dict]:
        """
        Initialises fMRI preprocessing:
          - Registers standard mask into native space.
          - Skull strips the first EPI volume.
          - Combines skull mask with parcel mask.
          - Saves final mask for use on all subsequent volumes.
        Returns: tuple (img_vol, preproc_state_dict)
        """
        try:
            self._log_info("Initialising fMRI preprocessing...")

            # Prepare debug/QA dir
            results_dir = experiment_folder if experiment_folder is not None else base_dir
            debug_dir = os.path.join(results_dir, "debug_preprocessing")
            os.makedirs(debug_dir, exist_ok=True)

            # make the first volume an ants object for saving
            epi_first_vol = ants.from_numpy(brain)
            
            # Save the native reference for clarity/QA
            ants.image_write(epi_first_vol, os.path.join(debug_dir, "native_first_vol.nii.gz"))
            
            
            mask_image_directory = os.path.join(base_dir, 'Data', 'mask')
            self.mask_img_name = self._folder_image_checker(mask_image_directory)
            
            stand_image_directory = os.path.join(base_dir, 'Data', 'standardImage')
            self.stand_img_name = self._folder_image_checker(stand_image_directory)

            # ----------------------------------------------------------------
            # 1. Skull-strip the first volume
            # ----------------------------------------------------------------
            self._log_info("Skull stripping first EPI volume...")
            brain_mask_np = self._quick_skull_strip(brain)
            brain_mask_img = ants.from_numpy(brain_mask_np,
                                             spacing=epi_first_vol.spacing,
                                             direction=epi_first_vol.direction)
            ants.image_write(brain_mask_img, os.path.join(debug_dir, "brain_mask_native.nii.gz"))

            # Save a QA of the skull-stripped volume (mask applied)
            stripped_native = epi_first_vol * brain_mask_img
            ants.image_write(stripped_native, os.path.join(debug_dir, "first_vol_stripped.nii.gz"))

            # ----------------------------------------------------------------
            # 2. Register standard parcel mask into native skull stripped space
            # ----------------------------------------------------------------
            parcel_in_native, img_vol = self._initialise_mask_in_native_space(
                base_directory=base_dir,
                brain=stripped_native.numpy(),
                mask_name=self.mask_img_name,
                standard_name=self.stand_img_name,
                save_dir=debug_dir
            )

            # ----------------------------------------------------------------
            # 3. Apply brain mask to parcel mask to be sure of no overhang
            # ----------------------------------------------------------------
            self._log_info("Combining brain mask with parcel mask...")
            parcel_brain_native = parcel_in_native.numpy() * brain_mask_np
            parcel_brain_native_img = ants.from_numpy(
                parcel_brain_native,
                spacing=parcel_in_native.spacing,
                direction=parcel_in_native.direction
            )

            # save out parcel mask in native space
            ants.image_write(brain_mask_img, os.path.join(debug_dir, "brain_mask_native.nii.gz"))
            ants.image_write(parcel_brain_native_img, os.path.join(debug_dir, "parcel_brain_mask_native.nii.gz"))
            self._log_info("Saved brain and combined parcel masks in debug_registration/")

            # Save PNG overlay for QA
            png_path = os.path.join(debug_dir, "parcel_brain_mask_overlay.png")
            display = plotting.plot_roi(
                roi_img=os.path.join(debug_dir, "parcel_brain_mask_native.nii.gz"),
                bg_img=os.path.join(debug_dir, "native_reference.nii.gz"),
                title="Parcel + Brain Mask Overlay",
                display_mode='ortho',
                draw_cross=False,
                cmap='tab20'
            )
            display.savefig(png_path)
            display.close()
            self._log_info(f"Saved mask overlay PNG: {png_path}")
            
            # Register to standard space for ROI extraction
            standard_img = ants.image_read(os.path.join(stand_image_directory, self.stand_img_name))
            native_to_standard_reg = self._register_and_align_image(stripped_native.numpy(), standard_img, init_flag=1)
            
            # detect the mask type
            self.mask_type = self._detect_mask_type(parcel_brain_native_img)
            
            # Save all necessary state for subsequent volumes
            preproc_state = {
                "native_space_ref": stripped_native,
                "parcel_brain_mask_native": parcel_brain_native_img,
                "mask_img_name": self.mask_img_name,
                "mask_type":self.mask_type,
                "stand_img_name": self.stand_img_name,
                "native_to_standard_transform": native_to_standard_reg
            }
            
            masked_img_vol = self._apply_mask(img_vol, preproc_state)
            
            self._log_info("fMRI preprocessing initialised successfully")
            return masked_img_vol, preproc_state
        except Exception as e:
            self.error_handler.log_critical(e, "fMRI initialisation")
            raise

    # -------------------------------------------------------------------------
    # REAL-TIME PREPROCESSING (subsequent volumes)
    # -------------------------------------------------------------------------
    def preprocess(self, raw_data: np.ndarray, preproc_state: dict) -> np.ndarray:
        """
        Preprocess subsequent volumes:
          - Registers new volume to native space.
          - Maintains internal buffer of registered volumes.
          - Applies windowed bandpass (if configured).
          - Applies mask.
        """
        try:
            self._log_debug("Starting fMRI preprocessing...")
    
            native_space_ref = preproc_state["native_space_ref"]
    
            # 1. Register incoming volume to native space
            registration = self._register_and_align_image(raw_data, native_space_ref, init_flag=0)
            
            moving = ants.from_numpy(raw_data, spacing=native_space_ref.spacing, direction=native_space_ref.direction)
            
            vol_in_native = ants.apply_transforms(
                fixed=native_space_ref,
                moving=moving,
                transformlist=registration['invtransforms'],
                interpolator='nearestNeighbor'
            )
            vol_registered = vol_in_native.numpy()
    
            # 2. Maintain internal buffer 
            if self.bandpass_window_size > 1:
                self._registered_buffer.append(vol_registered)
                if len(self._registered_buffer) > self.bandpass_window_size:
                    self._registered_buffer.pop(0)
            else:
                self._registered_buffer = [vol_registered]
    
            # 3. Apply bandpass if we have enough data
            if self.bandpass_window_size > 1 and len(self._registered_buffer) >= 2:
                
                filtered_vol = self.windowed_bandpass(np.stack(self._registered_buffer, axis=-1))
                
            else:
                
                filtered_vol = vol_registered
    
            # 4. Apply mask and return final volume
            masked_vol = self._apply_mask(filtered_vol, preproc_state)
            self._log_debug("fMRI preprocessing completed successfully")
    
            return masked_vol
    
        except Exception as e:
            self.error_handler.handle_error(e, "fMRI preprocessing")
            raise

    # -------------------------------------------------------------------------
    # REGISTRATION
    # -------------------------------------------------------------------------
    def _register_and_align_image(self, data_received: np.ndarray, fixed_bold: ants.ANTsImage, init_flag: bool) -> dict:
        """
        Register and align an image using ANTs.
        Uses a more intensive registration for the initial volume.
        """
        try:
            moving = ants.from_numpy(data_received, spacing=fixed_bold.spacing, direction=fixed_bold.direction)
            if init_flag == 1:
                self._log_debug("Performing initial SyNRA registration...")
                registration = ants.registration(fixed=fixed_bold, moving=moving, type_of_transform='SyNRA')
            else:
                self._log_debug("Performing quick rigid registration...")
                registration = ants.registration(fixed=fixed_bold, moving=moving, type_of_transform='QuickRigid')
            return registration
        except Exception as e:
            self.error_handler.handle_error(e, "image registration")
            raise

    # -------------------------------------------------------------------------
    # SKULL STRIPPING
    # -------------------------------------------------------------------------
    def _quick_skull_strip(self, volume: np.ndarray) -> np.ndarray:
        
        self._log_info("Performing skull stripping with nilearn.compute_epi_mask...")
    
        img = nib.Nifti1Image(volume, np.eye(4))
        mask_img = compute_epi_mask(img)
        mask = mask_img.get_fdata().astype(bool)
    
        # Fill holes slice by slice
        filled_mask = np.zeros_like(mask)
        for z in range(mask.shape[2]):
            filled_mask[:, :, z] = ndi.binary_fill_holes(mask[:, :, z])
    
        self._log_info("Skull stripping completed successfully")
        return filled_mask.astype(np.uint8)
    
    # -------------------------------------------------------------------------
    # MASK APPLICATION
    # -------------------------------------------------------------------------
    def _apply_mask(self, volume_in: np.ndarray, preproc_state: dict) -> np.ndarray:
        """
        Apply a mask to the volume.
        Supports both binary masks and parcellation masks.
        Always returns the mask as a flattened 1D array, 
        either voxels or parcels depending on the mask type.
        """
        try:
            in_flattened = volume_in.flatten().reshape(-1, 1)
            mask = preproc_state["parcel_brain_mask_native"]
            mask_as_array = mask.numpy()
            mask_flattened = mask_as_array.flatten().reshape(-1, 1)

            if preproc_state["mask_type"] == 'roi':
                binary_indexes = np.where(mask_flattened == 1)[0]
                masked_volume_flat = in_flattened[binary_indexes]
            elif preproc_state["mask_type"] == 'parcellation':
                unique_labels = np.unique(mask_flattened[mask_flattened > 0])
            
                # return mean per parcel
                masked_values = []
                for label in unique_labels:
                    parcel_values = in_flattened[mask_flattened == label]
                    masked_values.append(parcel_values.mean())
                masked_volume_flat = np.array(masked_values).reshape(-1, 1)
            else:
                self._log_warning("No valid mask found, using unmasked volume")
                masked_volume_flat = in_flattened
            return masked_volume_flat
        except Exception as e:
            self.error_handler.handle_error(e, "mask application")
            raise

    def _extract_roi_means(self, volume_in, roi_masks, preproc_state):
        """
        Extract mean signal from one or more ROI masks.
        """
        roi_means = []
        for mask_path in roi_masks:
            mask = ants.image_read(mask_path)
            mask_native = ants.apply_transforms(
                fixed=volume_in,
                moving=mask,
                transformlist=preproc_state["native_to_standard_transform"],
                interpolator='nearestNeighbor'
            )
            roi_voxels = volume_in.numpy()[mask_native.numpy() > 0]
            roi_means.append(np.mean(roi_voxels) if roi_voxels.size > 0 else 0.0)
        return np.array(roi_means)

    # -------------------------------------------------------------------------
    # PARCEL/ROI MASK INITIALISATION (standard → native)
    # -------------------------------------------------------------------------
    def _initialise_mask_in_native_space(self, base_directory: str, brain: np.ndarray, mask_name: str, standard_name: str, save_dir: str) -> Tuple[ants.ANTsImage, np.ndarray]:
        """
        Register standard space image and mask into native EPI space.
        Returns the warped mask and the first volume as an ANTs image.
        """
        try:
            self._log_info("Initialising mask in native space...")

            # Load mask image
            mask_image_directory = os.path.join(base_directory, 'Data', 'mask')
            mask_img = ants.image_read(os.path.join(mask_image_directory, self.mask_img_name))
            
            # load standard image
            stand_image_directory = os.path.join(base_directory, 'Data', 'standardImage')
            standard_img = ants.image_read(os.path.join(stand_image_directory, self.stand_img_name))
            
            # Register to native space
            initial_volume = ants.from_numpy(brain, direction=standard_img.direction, spacing=standard_img.spacing)
            native_to_standard_reg = self._register_and_align_image(brain, standard_img, init_flag=1)
            maskWarped = ants.apply_transforms(
                fixed=initial_volume,
                moving=mask_img,
                transformlist=native_to_standard_reg['invtransforms'],
                interpolator='nearestNeighbor'
            )

            native_img_path = os.path.join(save_dir, "native_reference.nii.gz")
            mask_img_path_out = os.path.join(save_dir, "mask_in_native_space.nii.gz")
            ants.image_write(initial_volume, native_img_path)
            ants.image_write(maskWarped, mask_img_path_out)

            self._log_info(f"Saved native reference: {native_img_path}")
            self._log_info(f"Saved warped mask: {mask_img_path_out}")

            # Save PNG overlay
            png_path = os.path.join(save_dir, "mask_registration_overlay.png")
            display = plotting.plot_roi(
                roi_img=mask_img_path_out,
                bg_img=native_img_path,
                title="Mask registered from standard → native space",
                display_mode='ortho',
                draw_cross=False,
                cmap='tab20'
            )
            display.savefig(png_path)
            display.close()

            self._log_info(f"Saved mask registration overlay PNG: {png_path}")
            self._log_info("Mask initialization completed successfully")
            return maskWarped, initial_volume.numpy()

        except Exception as e:
            self.error_handler.handle_error(e, "mask initialization")
            raise

    def _detect_mask_type(self, mask_img):
        """
        Determine if an ANTs image mask is a binary ROI mask or a parcellation mask.
        Returns 'roi' or 'parcellation'.
        """
    
        data = mask_img.numpy()
        unique_vals = np.unique(data[data > 0])  # ignore zeros
        self._log_info(f"Mask unique nonzero values: {unique_vals}")
    
        if len(unique_vals) == 1:
            return "roi"
        else:
            return "parcellation"
    # -------------------------------------------------------------------------
    # BANDPASS FILTER
    # -------------------------------------------------------------------------
    def windowed_bandpass(self, buffer_data: np.ndarray) -> np.ndarray:
        # TODO: Implement your windowed bandpass filter here
        # For now, just return the last volume in the buffer
        return buffer_data[..., -1]

    # -------------------------------------------------------------------------
    # UTILS
    # -------------------------------------------------------------------------
    def _folder_image_checker(self, folder_path: str) -> str:
        """
        Checks that exactly one image file exists in the folder and returns its filename (not full path).
        """
        try:
            image_extensions = ['.nii', '.nii.gz', '.nrrd', '.mgz', '.mha', '.mhd', '.dcm']
            image_files = []
            for ext in image_extensions:
                image_files.extend(glob.glob(os.path.join(folder_path, f'*{ext}')))
            
            if len(image_files) == 0:
                raise ValueError(f"No image files found in folder: {folder_path}")
            if len(image_files) > 1:
                raise ValueError(f"Multiple image files found in folder: {folder_path}. Files: {image_files}")
            
            filename = os.path.basename(image_files[0])
            self._log_debug(f"Found image file: {filename}")
            return filename
    
        except Exception as e:
            self.error_handler.handle_error(e, "image file checking")
            raise
    
