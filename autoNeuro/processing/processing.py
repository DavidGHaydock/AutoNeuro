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
from typing import Optional, Tuple, Any
from utils.error_handling import ErrorHandler
import nibabel as nib
from nilearn import plotting
from nilearn.masking import compute_epi_mask
import scipy.ndimage as ndi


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

    def initialise(self, data: np.ndarray, base_dir: str, config: Any) -> np.ndarray:
        raise NotImplementedError
    
    def preprocess(self, data: np.ndarray, config: Any) -> np.ndarray:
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
    def __init__(self, logger=None):
        super().__init__(logger)
        self.masked_image_in_native_space = None
        self.parcel_brain_mask_native = None  # final mask to apply to all volumes

    # -------------------------------------------------------------------------
    # INITIALISATION (first volume)
    # -------------------------------------------------------------------------
    def initialise(self, brain: np.ndarray, base_dir: str, config: Any) -> np.ndarray:
        """
        Initialises fMRI preprocessing:
          - Registers standard mask into native space.
          - Skull strips the first EPI volume.
          - Combines skull mask with parcel mask.
          - Saves final mask for use on all subsequent volumes.
        """
        try:
            self._log_info("Initialising fMRI preprocessing...")
            
            # Prepare debug/QA dir
            results_dir = getattr(config, "experiment_folder", base_dir)
            debug_dir = os.path.join(results_dir, "debug_preprocessing")
            os.makedirs(debug_dir, exist_ok=True)
            
            # make the first volume an ants object for saving
            epi_first_vol = ants.from_numpy(brain)
            self.native_first_vol = epi_first_vol
            # Save the native reference for clarity/QA
            ants.image_write(epi_first_vol, os.path.join(debug_dir, "native_first_vol.nii.gz"))
            
            # ----------------------------------------------------------------
            # 1. Skull-strip the first volume
            # ----------------------------------------------------------------
            self._log_info("Skull stripping first EPI volume...")
            brain_mask_np = self.quick_skull_strip(brain)
            brain_mask_img = ants.from_numpy(brain_mask_np,
                                             spacing=epi_first_vol.spacing,
                                             direction=epi_first_vol.direction)
            ants.image_write(brain_mask_img, os.path.join(debug_dir, "brain_mask_native.nii.gz"))
 
            # Save a QA of the skull-stripped volume (mask applied)
            stripped_native = epi_first_vol * brain_mask_img
            # save for qa
            ants.image_write(stripped_native, os.path.join(debug_dir, "first_vol_stripped.nii.gz"))
            
            # IMPORTANT - stores the reference initial volume for subsequent
            # volumes to be registered to!
            config.native_space_ref = stripped_native
            
            # ----------------------------------------------------------------
            # 2. Register standard parcel mask into native skull stripped space
            # ----------------------------------------------------------------
            parcel_in_native, img_vol = self.initialise_mask_in_native_space(
                base_directory=base_dir,
                brain=stripped_native.numpy(),
                mask_name=getattr(config, "mask_img_name", None),
                save_dir=debug_dir,
                config=config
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

            # Store final mask for all subsequent volumes
            self.parcel_brain_mask_native = parcel_brain_native_img
            
            ## IMPORTANT - stores the parcel mask for subsequent volumes
            config.parcel_brain_mask_native = parcel_brain_native_img

            self._log_info("fMRI preprocessing initialised successfully")
            return img_vol
        except Exception as e:
            self.error_handler.log_critical(e, "fMRI initialisation")
            raise

    # -------------------------------------------------------------------------
    # REAL-TIME PREPROCESSING (subsequent volumes)
    # -------------------------------------------------------------------------
    def preprocess(self, raw_data: np.ndarray, config: Any) -> np.ndarray:
        """
        Preprocess subsequent volumes:
          - Registers new volume to native space.
          - Applies precomputed parcel+brain mask.
        """
        try:
            self._log_debug("Starting fMRI preprocessing...")

            # ----------------------------------------------------------------
            # 1. Register and align new volume to initial volume
            # ----------------------------------------------------------------
            
            # register with rigid body transform
            registration = self.register_and_align_image(
                raw_data, config.native_space_ref, init_flag=0
            )
            moving = ants.from_numpy(
                raw_data,
                spacing=config.native_space_ref.spacing,
                direction=config.native_space_ref.direction
            )
            # 
            vol_in_native = ants.apply_transforms(
                fixed=config.native_space_ref,
                moving=moving,
                transformlist=registration['invtransforms'],
                interpolator='nearestNeighbor'
            )

            # ----------------------------------------------------------------
            # 2. Apply the brain mask to this volume
            # ----------------------------------------------------------------
            if hasattr(config, "parcel_brain_mask_native"):
                masked_vol = vol_in_native.numpy() * (config.parcel_brain_mask_native.numpy() > 0)
            else:
                self._log_warning("No parcel+brain mask available; returning unmasked volume.")
                masked_vol = vol_in_native.numpy()
                
            self._log_debug("fMRI preprocessing completed successfully")
            return masked_vol

        except Exception as e:
            self.error_handler.handle_error(e, "fMRI preprocessing")
            raise

    # -------------------------------------------------------------------------
    # REGISTRATION
    # -------------------------------------------------------------------------
    def register_and_align_image(self, data_received: np.ndarray, fixed_bold: ants.ANTsImage, init_flag: bool) -> dict:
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
    def quick_skull_strip(self, volume: np.ndarray) -> np.ndarray:
        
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
    def apply_mask(self, volume_in: np.ndarray, mask_image: ants.ANTsImage) -> np.ndarray:
        """
        Apply a mask to the volume.
        Supports both binary masks and parcellation masks.
        """
        try:
            in_flattened = volume_in.flatten().reshape(-1, 1)
            mask_as_array = mask_image.numpy()
            mask_flattened = mask_as_array.flatten().reshape(-1, 1)
            mask_parcel_ids = np.unique(mask_flattened)[1:]  # Skip background (assumed 0)

            if len(mask_parcel_ids) == 1:
                binary_indexes = np.where(mask_flattened == 1)[0]
                masked_in_volume = in_flattened[binary_indexes]
            elif len(mask_parcel_ids) > 1:
                parcel_ids_indexes = [np.where(mask_flattened == mask_id)[0] for mask_id in mask_parcel_ids]
                parcel_averages = [np.mean(in_flattened[parcel_idx]) for parcel_idx in parcel_ids_indexes]
                masked_in_volume = np.array(parcel_averages)
            else:
                self._log_warning("No valid mask found, using unmasked volume")
                masked_in_volume = in_flattened
            return masked_in_volume
        except Exception as e:
            self.error_handler.handle_error(e, "mask application")
            raise

    def extract_roi_means(self, volume_in, roi_masks, config):
        """
        Extract mean signal from one or more ROI masks.
        """
        roi_means = []
        for mask_path in roi_masks:
            mask = ants.image_read(mask_path)
            mask_native = ants.apply_transforms(
                fixed=volume_in,
                moving=mask,
                transformlist=config.native_to_standard_transform,
                interpolator='nearestNeighbor'
            )
            roi_voxels = volume_in.numpy()[mask_native.numpy() > 0]
            roi_means.append(np.mean(roi_voxels) if roi_voxels.size > 0 else 0.0)
        return np.array(roi_means)

    # -------------------------------------------------------------------------
    # PARCEL/ROI MASK INITIALISATION (standard → native)
    # -------------------------------------------------------------------------
    def initialise_mask_in_native_space(self, base_directory: str, brain: np.ndarray, mask_name: str, save_dir: str, config: Any) -> Tuple[ants.ANTsImage, np.ndarray]:
        """
        Register standard space image and mask into native EPI space.
        Returns the warped mask and the first volume as an ANTs image.
        """
        try:
            self._log_info("Initialising mask in native space...")

            # Load standard image
            stand_image_directory = os.path.join(base_directory, 'Data', 'standardImage')
            standard_name = self.folder_image_checker(stand_image_directory)
            standard_img = ants.image_read(os.path.join(stand_image_directory, standard_name))

            # Load mask image
            mask_image_directory = os.path.join(base_directory, 'Data', 'mask')
            mask_name = self.folder_image_checker(mask_image_directory)
            mask_img = ants.image_read(os.path.join(mask_image_directory, mask_name))

            # Register to native space
            initial_volume = ants.from_numpy(brain, direction=standard_img.direction, spacing=standard_img.spacing)
            native_to_standard_reg = self.register_and_align_image(brain, standard_img, init_flag=1)
            maskWarped = ants.apply_transforms(
                fixed=initial_volume,
                moving=mask_img,
                transformlist=native_to_standard_reg['invtransforms'],
                interpolator='nearestNeighbor'
            )
            
            config.native_to_standard_transform = native_to_standard_reg['invtransforms']
            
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

    # -------------------------------------------------------------------------
    # UTILS
    # -------------------------------------------------------------------------
    def folder_image_checker(self, folder_path: str) -> str:
        """
        Checks that exactly one image file exists in the folder and returns its filename.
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
            self._log_debug(f"Found image file: {image_files[0]}")
            return image_files[0]
        except Exception as e:
            self.error_handler.handle_error(e, "image file checking")
            raise



class EEGProcessor(Preprocessor):
    """EEG preprocessing implementation."""
    def __init__(self, logger=None):
        super().__init__(logger)
        self.sampling_rate: Optional[float] = None
        self.n_channels: Optional[int] = None
        self.filters = {}

    def initialise(self, data: np.ndarray, base_dir: str, config: Any) -> np.ndarray:
        """Initialize EEG preprocessing."""
        try:
            self._log_info("Initializing EEG preprocessing...")
            self.sampling_rate = config.eeg_sampling_rate
            self.n_channels = config.eeg_channels
            
            # Initialize filters if needed
            if hasattr(config, 'low_freq') and hasattr(config, 'high_freq'):
                self._initialize_filters(config.low_freq, config.high_freq)
            
            self._log_info("EEG preprocessing initialized successfully")
            return data
            
        except Exception as e:
            self.error_handler.handle_error(e, "EEG initialization")
            raise
    
    def preprocess(self, data: np.ndarray, config: Any) -> np.ndarray:
        """Preprocess EEG data, including channel selection using a slice rule."""
        try:
            original_shape = data.shape
            # Debug: Check if this is block-level or point-level preprocessing
            if data.shape[0] > 1000:  # Block-level preprocessing (many timepoints)
                self.logger.info(f"BLOCK-LEVEL EEG preprocessing for data shape: {original_shape}")

            self._log_debug(f"Starting EEG preprocessing for data shape: {original_shape}")
            
            # --- Channel Selection using Slice Rule ---
            slice_rule = config.eeg_channel_slice_rule
            
            if slice_rule:
                self.logger.debug(f"Attempting to apply channel slice rule: '{slice_rule}'")
                try:
                    # Basic parsing for 'start:stop' format
                    parts = slice_rule.split(':')
                    if len(parts) > 2:
                        raise ValueError("Slice rule can have at most one colon (e.g., 'start:stop')")
                        
                    start_str = parts[0].strip()
                    stop_str = parts[1].strip() if len(parts) > 1 else ''

                    # Convert parts to integers or None if empty
                    start = int(start_str) if start_str else None
                    stop = int(stop_str) if stop_str else None

                    # Create the slice object
                    channel_slice = slice(start, stop)
                    
                    # Apply the slice (assuming data shape is (channels, timepoints))
                    data = data[channel_slice, :]
                    self.logger.debug(f"Data shape after applying slice '{slice_rule}': {data.shape}")
                    
                    # Check if slicing resulted in empty data
                    if data.shape[0] == 0:
                         self.error_handler.log_warning(f"Slice rule '{slice_rule}' resulted in selection of 0 channels from original shape {original_shape}. Processing all channels instead.")
                         data = self._get_original_data_somehow(original_shape)

                except ValueError as e:
                    self.error_handler.handle_error(ValueError(f"Invalid slice rule format '{slice_rule}': {e}"), "EEG channel slicing")
                    self.logger.warning("Processing all channels due to invalid slice rule.")
                except IndexError as e:
                     self.error_handler.handle_error(e, f"EEG channel slicing (IndexError with rule '{slice_rule}')")
                     self.logger.warning(f"Slice rule '{slice_rule}' likely out of bounds for shape {original_shape}. Processing all channels.")
                except Exception as e:
                    self.error_handler.handle_error(e, f"EEG channel slicing (rule: '{slice_rule}')")
                    self.logger.warning("Processing all channels due to unexpected error in slicing.")
            else:
                 self.logger.debug("No channel slice rule specified, processing all channels.")
            # --- End Channel Selection ---

            if hasattr(self, 'filters') and self.filters:
                data = self._bandpass_filter(data)
            
            # Remove artifacts (placeholder)
            data = self._remove_artifacts(data)
            
            self._log_debug("EEG preprocessing completed successfully")
            return data
            
        except Exception as e:
            self.error_handler.handle_error(e, "EEG preprocessing")
            raise # Re-raise errors during preprocessing
    
    def _initialize_filters(self, low_freq: float, high_freq: float) -> None:
        """Initialize bandpass filters."""
        try:
            self._log_debug(f"Initializing filters: {low_freq}-{high_freq} Hz")
            pass
        except Exception as e:
            self.error_handler.handle_error(e, "filter initialization")

    def _bandpass_filter(self, data: np.ndarray) -> np.ndarray:
        """Apply bandpass filter to EEG data."""
        try:
            # Implementation would depend on your filtering library
            self._log_debug("Applying bandpass filter")
            return data
        except Exception as e:
            self.error_handler.handle_error(e, "bandpass filtering")
            return data
    
    def _remove_artifacts(self, data: np.ndarray) -> np.ndarray:
        """Remove common EEG artifacts."""
        try:
            # Implementation would depend on your artifact removal method
            self._log_debug("Removing artifacts")
            return data
        except Exception as e:
            self.error_handler.handle_error(e, "artifact removal")
            return data

