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
from typing import Optional, List, Tuple, Any
# from nilearn.maskers import NiftiLabelsMasker  # Unused import
from utils.error_handling import ErrorHandler
import nibabel as nib
from nilearn import plotting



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

    def initialise(self, brain: np.ndarray, base_dir: str, config: Any) -> np.ndarray:
        """
        fMRI initialisation:
          - Sets dimensions.
          - Obtains a mask in the native space by registering a standard image and mask.
          - Returns the reference image volume.
        """
        try:
            self._log_info("Initializing fMRI preprocessing...")
            mask_in_native_space, image_vol = self.initialise_mask_in_native_space(
                base_dir, brain, config.mask_img_name, config)
            config.masked_image_in_native_space = mask_in_native_space
            self.masked_image_in_native_space = mask_in_native_space
            self._log_info("fMRI preprocessing initialized successfully")
            return image_vol
        except Exception as e:
            self.error_handler.log_critical(e, "fMRI initialization")
            raise

    def preprocess(self, raw_data: np.ndarray, config: Any) -> np.ndarray:
        """
        fMRI preprocessing:
          - Registers the raw data to native space.
          - Applies the mask.
          - Returns the processed volume.
        """
        try:
            self._log_debug("Starting fMRI preprocessing...")
            # Register and align image
            registration = self.register_and_align_image(
                raw_data, config.masked_image_in_native_space, init_flag=0)
            # Convert to ANTs format
            moving = ants.from_numpy(
                raw_data,
                spacing=config.masked_image_in_native_space.spacing,
                direction=config.masked_image_in_native_space.direction
            )
            # Apply transformation
            vol_in_native = ants.apply_transforms(
                fixed=config.masked_image_in_native_space,
                moving=moving,
                transformlist=registration['invtransforms'],
                interpolator='nearestNeighbor'
            )
            # Apply mask based on preprocessing mode
            if config.preprocessing_mode == 'voxel_wise':
                # Return voxel-wise registered volume (brain voxels only)
                # TODO: Apply brain mask when available to remove skull/CSF
                masked_vol = vol_in_native.numpy()
            elif config.preprocessing_mode == 'custom_masks':
                # Apply custom Neurosynth masks
                masked_vol = self.apply_custom_masks(vol_in_native, config)
            else:  # 'parcellated' (default)
                # Apply Schaefer parcellation
                masked_vol = self.apply_mask(vol_in_native, config.masked_image_in_native_space)
            
            self._log_debug("fMRI preprocessing completed successfully")
            return masked_vol
        except Exception as e:
            self.error_handler.handle_error(e, "fMRI preprocessing")
            raise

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

    def apply_custom_masks(self, volume_in: ants.ANTsImage, config: Any) -> np.ndarray:
        """
        This is an example of how to apply custom masks for BOLD metrics. In this case applying speech perception and visual words masks.
        Apply custom Neurosynth masks for BOLD metrics.
        Returns [auditory_mean, visual_mean] for each volume.
        """
        try:
            # Load custom masks
            auditory_mask_path = config.auditory_mask_path
            visual_mask_path = config.visual_mask_path
            
            if not os.path.exists(auditory_mask_path) or not os.path.exists(visual_mask_path):
                self._log_warning(f"Custom masks not found: auditory={auditory_mask_path}, visual={visual_mask_path}")
                self._log_warning("Falling back to Schaefer parcellation")
                return self.apply_mask(volume_in, config.masked_image_in_native_space)
            
            # Load masks
            self._log_debug(f"Loading custom masks: {auditory_mask_path}, {visual_mask_path}")
            auditory_mask = ants.image_read(auditory_mask_path)
            visual_mask = ants.image_read(visual_mask_path)
            self._log_debug(f"Custom masks loaded successfully")
            
            # Register masks to native space using the same transform as the Schaefer mask
            self._log_debug("Registering custom masks to native space...")
            auditory_mask_native = ants.apply_transforms(
                fixed=volume_in, 
                moving=auditory_mask, 
                transformlist=config.native_to_standard_transform, 
                interpolator='nearestNeighbor'
            )
            visual_mask_native = ants.apply_transforms(
                fixed=volume_in, 
                moving=visual_mask, 
                transformlist=config.native_to_standard_transform, 
                interpolator='nearestNeighbor'
            )
            
            # Apply masks to get mean values
            volume_data = volume_in.numpy()
            auditory_mask_data = auditory_mask_native.numpy()
            visual_mask_data = visual_mask_native.numpy()
            
            # Get voxels where mask > 0
            auditory_voxels = volume_data[auditory_mask_data > 0]
            visual_voxels = volume_data[visual_mask_data > 0]
            
            # Calculate mean values
            auditory_mean = np.mean(auditory_voxels) if len(auditory_voxels) > 0 else 0.0
            visual_mean = np.mean(visual_voxels) if len(visual_voxels) > 0 else 0.0
            
            # Return [auditory_mean, visual_mean]
            result = np.array([auditory_mean, visual_mean])
            
            self._log_debug(f"Custom mask processing: auditory_mean={auditory_mean:.3f}, visual_mean={visual_mean:.3f}")
            self._log_debug(f"Custom mask result shape: {result.shape}")
            return result
            
        except Exception as e:
            self.error_handler.handle_error(e, "custom mask application")
            # Fallback to Schaefer parcellation
            return self.apply_mask(volume_in, config.masked_image_in_native_space)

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


    def initialise_mask_in_native_space(self, base_directory: str, brain: np.ndarray, mask_name: str, config: Any) -> Tuple[ants.ANTsImage, np.ndarray]:
        
        try:
            self._log_info("Initialising mask in native space...")
            
            # Load standard image
            stand_image_directory = os.path.join(base_directory, 'Data', 'standardImage')
            standard_name = self.folder_image_checker(stand_image_directory)
            standard_image_path = os.path.join(stand_image_directory, standard_name)
            standard_img = ants.image_read(standard_image_path)
            
            # Load mask image
            mask_image_directory = os.path.join(base_directory, 'Data', 'mask')
            mask_name = self.folder_image_checker(mask_image_directory)
            mask_image_path = os.path.join(mask_image_directory, mask_name)
            mask_img = ants.image_read(mask_image_path)
    
            # Register to native space
            initial_volume = ants.from_numpy(brain, direction=standard_img.direction, spacing=standard_img.spacing)
            native_to_standard_reg = self.register_and_align_image(brain, standard_img, init_flag=1)
            maskWarped = ants.apply_transforms(
                fixed=initial_volume,
                moving=mask_img,
                transformlist=native_to_standard_reg['invtransforms'],
                interpolator='nearestNeighbor'
            )
            
            # Store transform for later use
            config.native_to_standard_transform = native_to_standard_reg['invtransforms']
    
            results_dir = getattr(config, "experiment_folder", base_directory)
            debug_dir = os.path.join(results_dir, "debug_registration")
            os.makedirs(debug_dir, exist_ok=True)
            
            native_img_path = os.path.join(debug_dir, "native_reference.nii.gz")
            mask_img_path_out = os.path.join(debug_dir, "mask_in_native_space.nii.gz")
            png_path = os.path.join(debug_dir, "mask_registration_overlay.png")
            ants.image_write(initial_volume, native_img_path)
            ants.image_write(maskWarped, mask_img_path_out)
            self._log_info(f"Saved native reference: {native_img_path}")
            self._log_info(f"Saved warped mask: {mask_img_path_out}")
            
            # Make a quick PNG overlay using nilearn
            png_path = os.path.join(debug_dir, "mask_registration_overlay.png")
            display = plotting.plot_roi(
                roi_img=mask_img_path_out,
                bg_img=native_img_path,
                title="Mask registered from standard → native space",
                display_mode='ortho',  # axial, sagittal, coronal all at once
                draw_cross=False,
                cmap='autumn'
            )
            display.savefig(png_path)
            display.close()
            self._log_info(f"Saved mask registration overlay PNG: {png_path}")
            
            self._log_info("Mask initialization completed successfully")
            return maskWarped, initial_volume.numpy()
        
        except Exception as e:
            self.error_handler.handle_error(e, "mask initialization")
            raise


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

