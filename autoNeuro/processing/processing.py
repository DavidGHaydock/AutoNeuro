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
from nilearn import plotting
from scipy.spatial.transform import Rotation
import subprocess
from pathlib import Path
from scipy.ndimage import binary_erosion

from utils.saving_utils import save_pickle
from utils.error_handling import ErrorHandler

from core.config import config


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
    
    def __init__(self, logger=None):
        super().__init__(logger)
        self.vol_idx = 1

    # -------------------------------------------------------------------------
    # INITIALISATION (first volume)
    # -------------------------------------------------------------------------
    def initialise(self, brain: np.ndarray, base_dir: str, experiment_folder=None) -> Tuple[np.ndarray, dict]:
        """
        Initialises fMRI preprocessing:
          - Registers standard mask into native space.
          - Skull strips the first EPI volume.
          - Combines skull mask with parcel mask.
          - Optionally runs SynthSeg and applies GM/WM/CSF masks.
        Returns: tuple (masked_img_vol, preproc_state, wm_val, csf_val)
        """
    
        try:
            self._log_info("[PROC] Initialising fMRI preprocessing...")
    
            # Prepare debug/QA dir
            self.debug_dir = experiment_folder
    
            # Convert first volume to ANTs image
            native_first_vol = ants.from_numpy(brain, direction=config.direction, spacing=config.epi_spacing)
            
            first_vol_path = os.path.join(self.debug_dir, "native_first_vol.nii.gz")
            ants.image_write(native_first_vol, first_vol_path)
    
            # Locate mask and standard images
            mask_image_directory = os.path.join(base_dir, 'Data', 'mask')
            self.mask_img_name = self._folder_image_checker(mask_image_directory)
    
            stand_image_directory = os.path.join(base_dir, 'Data', 'standardImage')
            self.stand_img_name = self._folder_image_checker(stand_image_directory)
            
            # Register standard parcel mask into native space
            parcel_in_native, initial_vol, standard_to_native_reg = self._initialise_mask_in_native_space(
                base_directory=base_dir,
                native_image=native_first_vol,
                mask_name=self.mask_img_name,
                standard_name=self.stand_img_name,
                save_dir=self.debug_dir
            )
            
            save_pickle(standard_to_native_reg,'initial_mask_registration', self.debug_dir)
    
            # Save parcel mask in native space
            ants.image_write(parcel_in_native, os.path.join(self.debug_dir, "parcel_brain_mask_native.nii.gz"))
            self._log_info("[PROC] Saved brain and combined parcel masks in debug_registration/")
    
            # Detect mask type
            self.mask_type = self._detect_mask_type(parcel_in_native)
    
            if config.apply_segmentation:
                self._log_info("[PROC] Running SynthSeg on native first volume...")

                # Run SynthSeg
                seg_masks = self.run_synthseg_and_get_masks(
                    epi_path=first_vol_path,
                    save_dir=self.debug_dir
                )
                
                gm_mask_native = seg_masks["gm"]
                wm_mask_native = seg_masks["wm_eroded"]
                csf_mask_native = seg_masks["csf_eroded"]
                
                # Get numpy arrays
                parcel_arr = parcel_in_native.numpy()
                gm_arr = gm_mask_native.numpy()
                
                # Intersection: keep parcels only where GM mask is 1
                parcel_gm_arr = parcel_arr * gm_arr
                
                # Convert back to ANTs image using the native parcel orientation
                parcel_gm = ants.from_numpy(
                    parcel_gm_arr,
                    spacing=parcel_in_native.spacing,
                    direction=parcel_in_native.direction,
                    origin=parcel_in_native.origin
                )
                
                # Save
                ants.image_write(parcel_gm, os.path.join(self.debug_dir, "parcel_gm_native.nii.gz"))

                # Overlay PNG for QA
                png_path = os.path.join(self.debug_dir, "parcel_gm_overlay.png")
                display = plotting.plot_roi(
                    roi_img=os.path.join(self.debug_dir, "parcel_gm_native.nii.gz"),
                    bg_img=os.path.join(self.debug_dir, "native_first_vol.nii.gz"),
                    title="Parcel ∩ Grey Matter",
                    display_mode='ortho',
                    draw_cross=False,
                    cmap='tab20'
                )
                display.savefig(png_path)
                display.close()
    
                # Save WM and CSF masks
                for name, img in [("wm_eroded", wm_mask_native), ("csf_eroded", csf_mask_native)]:
                    ants.image_write(img, os.path.join(self.debug_dir, f"{name}.nii.gz"))
                    display = plotting.plot_roi(
                        roi_img=os.path.join(self.debug_dir, f"{name}.nii.gz"),
                        bg_img=os.path.join(self.debug_dir, "native_first_vol.nii.gz"),
                        title=f"{name} mask",
                        display_mode='ortho',
                        draw_cross=False,
                        cmap='Reds'
                    )
                    display.savefig(os.path.join(self.debug_dir, f"{name}_overlay.png"))
                    display.close()
    
                preproc_state = {
                    "native_space_ref": native_first_vol,
                    "parcel_brain_mask_native": parcel_gm,
                    "mask_img_name": self.mask_img_name,
                    "mask_type": self.mask_type,
                    "stand_img_name": self.stand_img_name,
                    "native_to_standard_transform": standard_to_native_reg,
                    "wm_core_mask": wm_mask_native,
                    "csf_core_mask": csf_mask_native,
                }
    
                masked_img_vol, wm_val, csf_val = self._apply_mask(initial_vol, preproc_state)
    
            else:
                preproc_state = {
                    "native_space_ref": native_first_vol,
                    "parcel_brain_mask_native": parcel_in_native,
                    "mask_img_name": self.mask_img_name,
                    "mask_type": self.mask_type,
                    "stand_img_name": self.stand_img_name,
                    "native_to_standard_transform": standard_to_native_reg,
                }
                masked_img_vol = self._apply_mask(initial_vol, preproc_state)
                wm_val, csf_val = None, None
    
            self._log_info("[PROC] fMRI preprocessing initialised successfully")
            return masked_img_vol, preproc_state, wm_val, csf_val
    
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
          - Applies mask.
        """
        
        try:
            self.logger.info("[PROC] Starting volume preprocessing...")
            
            # get the native volume reference from input
            native_space_ref = preproc_state["native_space_ref"]
            
            # Register incoming volume to native space
            registration = self._register_and_align_image(raw_data, native_space_ref, init_flag=0)
            
            # compute the motion parameters for this volume to the native volume
            motion_params = self._compute_motion_params(registration)
            
            self.vol_idx += 1
            
            # the volume in that will be registered to native space
            moving = ants.from_numpy(raw_data, spacing=config.epi_spacing, direction=config.direction)
            
            # apply the computed transform
            vol_in_native = ants.apply_transforms(
                fixed=native_space_ref,
                moving=moving,
                transformlist=registration['invtransforms'],
                interpolator='nearestNeighbor'
            )
            
            # Apply mask and return final volume
            if config.apply_segmentation:
                masked_vol, wm_val, csf_val = self._apply_mask(vol_in_native, preproc_state)
            else:
                masked_vol = self._apply_mask(vol_in_native, preproc_state)
                wm_val, csf_val = None, None

            self.logger.info(f"[PROC] fMRI preprocessing completed on volume with output shape {masked_vol.shape}" )
            
            return masked_vol, motion_params, wm_val, csf_val
        
        except Exception as e:
            self.error_handler.handle_error(e, "fMRI preprocessing")
            raise

    # -------------------------------------------------------------------------
    # REGISTRATION
    # -------------------------------------------------------------------------
    def _register_and_align_image(self, moving_data: np.ndarray, fixed_epi: ants.ANTsImage, init_flag: bool) -> dict:
        """
        Register moving_data (NumPy array) to fixed_epi (ANTs image).
        If init_flag=1, use full SyNRA registration, else QuickRigid.
        """
        
        try:
            # Convert moving_data numpy array to ANTs image
            moving_img = ants.from_numpy(
                moving_data,
                spacing=config.epi_spacing,
                direction=config.direction
            )
            
            if init_flag:
                self.logger.info("[PROC] Performing initial SyNRA registration...")
                registration = ants.registration(
                    fixed=fixed_epi,
                    moving=moving_img,
                    type_of_transform='SyNRA'
                )
            else:
                self.logger.info("[PROC] Performing quick rigid registration...")
                registration = ants.registration(
                    fixed=fixed_epi,
                    moving=moving_img,
                    type_of_transform='QuickRigid'
                )
                
                
            return registration
        
        except Exception as e:
            self.error_handler.handle_error(e, "image registration")
            raise
    
    def _compute_motion_params(self, transform, full_dof: bool = False):
        
        tx = ants.read_transform(transform["fwdtransforms"][0])
        
        # Full 12 DOF affine: extract full affine matrix and translation
        A = tx.parameters[:9].reshape(3, 3)
        t = tx.parameters[9:]
        
        # Extract rotations
        rot = Rotation.from_matrix(A)
        rx, ry, rz = rot.as_euler("xyz", degrees=False)
        
        if full_dof:
            
            # Extract scales/shears from the matrix
            # Compute scale factors
            sx = np.linalg.norm(A[:, 0])
            sy = np.linalg.norm(A[:, 1])
            sz = np.linalg.norm(A[:, 2])
            
            # Shear components
            shxy = (A[0, 1]) / sy
            shxz = (A[0, 2]) / sz
            shyz = (A[1, 2]) / sz
            
            motion_params = np.asarray(
                [t[0], t[1], t[2], rx, ry, rz, sx, sy, sz, shxy, shxz, shyz],
                dtype=np.float64
            )
        
        else:
            # just grab the first 6
            motion_params = np.asarray(
                [t[0], t[1], t[2], rx, ry, rz],
                dtype=np.float64
                )
            
        return motion_params
    
    
    # -------------------------------------------------------------------------
    # MASK APPLICATION
    # -------------------------------------------------------------------------
    def _apply_mask(self, volume_in, preproc_state: dict) -> np.ndarray:
        """
        Apply a mask to the volume.
        Supports both binary masks and parcellation masks.
        Always returns the mask as a flattened 1D array, 
        either voxels or parcels depending on the mask type.
        """
        
        try:
            vol_in_arr = volume_in.numpy()
            
            in_flattened = volume_in.flatten().reshape(-1, 1)
            self.logger.debug(f"[MASK] Flattened input volume shape: {in_flattened.shape}")
            
            mask = preproc_state["parcel_brain_mask_native"]
            mask_as_array = mask.numpy()
            mask_flattened = mask_as_array.flatten().reshape(-1, 1)
            
            self.logger.debug(f"[MASK] Mask shape: {mask_as_array.shape}, Flattened mask shape: {mask_flattened.shape}")
            
            if preproc_state["mask_type"] == 'roi':
                
                binary_indexes = np.where(mask_flattened == 1)[0]
                self.logger.debug(f"[MASK] ROI mask - number of voxels selected: {len(binary_indexes)}")
                
                masked_volume_flat = in_flattened[binary_indexes]
                self.logger.debug(f"[MASK] Masked volume shape (ROI): {masked_volume_flat.shape}")
                
            elif preproc_state["mask_type"] == 'parcellation':
                
                unique_labels = np.unique(mask_flattened[mask_flattened > 0])
                self.logger.debug(f"[MASK] Parcellation mask - unique labels: {unique_labels}")
                
                masked_values = []
                
                for label in unique_labels:
                    
                    parcel_values = in_flattened[mask_flattened == label]
                    self.logger.debug(f"[MASK] Parcel {label} values shape: {parcel_values.shape}")
                    
                    masked_values.append(parcel_values.mean())
                    
                masked_volume_flat = np.array(masked_values).reshape(-1, 1)
                self.logger.debug(f"[MASK] Masked volume shape (parcellation): {masked_volume_flat.shape}")
                
            else:
                
                self.logger.warning("[MASK] No valid mask found, using unmasked volume")
                
                masked_volume_flat = in_flattened
                self.logger.debug(f"[MASK] Masked volume shape (unmasked fallback): {masked_volume_flat.shape}")
                
            
            if not config.apply_segmentation:
                
                return masked_volume_flat

            # ---- WM / CSF regressors from SAME registered volume ----
            else:   
                wm_mask = preproc_state["wm_core_mask"]
                csf_mask = preproc_state["csf_core_mask"]
                
                wm_mask_arr = wm_mask.numpy().astype(bool)
                csf_mask_arr = csf_mask.numpy().astype(bool)
                
                # Make sure they match the shape of volume_in
                if wm_mask_arr.shape != vol_in_arr.shape:
                    wm_mask_arr = np.reshape(wm_mask_arr, vol_in_arr.shape)
                if csf_mask_arr.shape != volume_in.shape:
                    csf_mask_arr = np.reshape(csf_mask_arr, vol_in_arr.shape)
                
                # Compute signals safely
                
                wm_signal = np.mean(vol_in_arr[wm_mask_arr])
                csf_signal = np.mean(vol_in_arr[csf_mask_arr])

        
                self.logger.info(f"[PROC] WM mean: {wm_signal:.5f} | CSF mean: {csf_signal:.5f}")
        
                return masked_volume_flat, wm_signal, csf_signal
            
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


    def _initialise_mask_in_native_space(
            self, 
            base_directory: str, 
            native_image, 
            mask_name: str, 
            standard_name: str, 
            save_dir: str
        ) -> Tuple[ants.ANTsImage, ants.ANTsImage]:
            """
            Register a standard space mask into native EPI space.
            Returns:
                - maskWarped: ANTs image of the mask in native space
                - initial_volume: ANTs image of the first native EPI volume
            """
            
            try:
                
                self._log_info("Initialising mask in native space...")
                
                # Load mask image
                mask_image_directory = os.path.join(base_directory, 'Data', 'mask')
                mask_img = ants.image_read(os.path.join(mask_image_directory, mask_name))

                # Resample mask to match EPI spacing
                mask_img = ants.resample_image(mask_img, native_image.spacing)

                # Load standard image
                stand_image_directory = os.path.join(base_directory, 'Data', 'standardImage')
                standard_img = ants.image_read(os.path.join(stand_image_directory, standard_name))
                
                # 2. deformable registration (fine alignment)
                self._log_info("Performing deformable registration...")
                
                deform_reg = ants.registration(
                    fixed=native_image,
                    moving=standard_img,
                    type_of_transform='SyNRA'
                )
                
                # Warp the mask using the same transforms (standard → native)
                maskWarped = ants.apply_transforms(
                    fixed=native_image,
                    moving=mask_img,
                    transformlist=deform_reg['fwdtransforms'],  # standard → native
                    interpolator='nearestNeighbor'
                )
                
                self._log_info("Mask initialization completed successfully")
                
                
                return maskWarped, native_image, deform_reg['fwdtransforms']
            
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
        
        if len(unique_vals) == 1:
         
            self._log_info("[PROC] Detected mask type ROI")
            return "roi"
        
        else:
            
            self._log_info("[PROC] Detected mask type Parcellation")
            return "parcellation"
    
    def run_synthseg_and_get_masks(self, epi_path: str, save_dir: str):
        """
        Run SynthSeg on a single EPI volume and return:
          - gm_mask
          - wm_mask
          - csf_mask
          - wm_eroded (core WM)
        as ANTs images.
        """
        
        freesurfer_python = Path(config.freesurfer_path + "/python/miniconda3_apple_dist/py3_8_13/bin/python")
        synthseg_script   = Path(config.freesurfer_path + "/python/scripts/mri_synthseg")
        
        # save path
        
        out_file = save_dir + "/epi_mask_synthseg_out.nii.gz"
        
        # ---- RUN SYNTHSEG ----
        # cmd = [
        #     str(freesurfer_python),
        #     str(synthseg_script),
        #     "--i", str(epi_path),
        #     "--o", str(out_file),
        #     "--robust",
        #     "--threads", f"{config.n_threads_seg}"
        # ]
        cmd = [
            "conda", "run",
            "-p", config.freesurfer_path + "/python/miniconda3_apple_dist/py3_8_13",
            str(synthseg_script),
            "--i", str(epi_path),
            "--o", str(out_file),
            "--robust",
            "--threads", str(config.n_threads_seg)
        ]
        subprocess.run(cmd, check=True)
        
        # ---- LOAD ----
        seg = ants.image_read(str(out_file))
        native_epi = ants.image_read(epi_path)
       
        # ---- REGISTER SEG TO NATIVE EPI ----
        native_epi = ants.image_read(epi_path)
        
        
        seg_native = ants.resample_image_to_target(
            image=seg,             # SynthSeg output
            target=native_epi,     # first EPI volume
            use_voxels=False,      # interpret spacing, not number of voxels
            interp_type='nearestNeighbor'  # important for labels
        )
        reg_seg_path = save_dir + "/epi_synthseg_native.nii.gz"
        ants.image_write(seg_native, reg_seg_path)
        
        # now seg_native replaces seg in all subsequent code
        seg_data = seg_native.numpy()
        
        # ---- LABELS ----
        gm_labels = [3, 42, 8, 47]
        gm_mask = np.isin(seg_data, gm_labels).astype(np.uint8)
        
        wm_labels = [2, 7, 41, 46]
        wm_mask = np.isin(seg_data, wm_labels).astype(np.uint8)
        
        csf_labels = [24, 4, 43, 5, 44, 14, 15]
        csf_mask = np.isin(seg_data, csf_labels).astype(np.uint8)
        
        # ---- EROSION WITH FALLBACK ----
        def safe_erode(data, iters):
            er = binary_erosion(data.astype(bool), iterations=iters)
            if er.sum() == 0:
                # retry smaller radius
                er = binary_erosion(data.astype(bool), iterations=max(1, iters-2))
                if er.sum() == 0:
                    return data
            return er.astype(np.uint8)
        
        wm_eroded = safe_erode(wm_mask, iters=2)
        csf_eroded = safe_erode(csf_mask, iters=1)
        
        # ---- BACK TO ANTs ----
        
        
        def to_ants(arr):
            img = ants.from_numpy(
                arr,
                origin=native_epi.origin,
                spacing=native_epi.spacing,
                direction=native_epi.direction
            )
            return img
        
        gm_mask_native = to_ants(gm_mask)
        wm_mask_native = to_ants(wm_mask)
        csf_mask_native = to_ants(csf_mask)
        ants.image_write(gm_mask_native, save_dir + "/gm_mask_native.nii.gz")
        ants.image_write(wm_mask_native, save_dir + "/wm_mask_native.nii.gz")
        ants.image_write(csf_mask_native, save_dir + "/csf_mask_native.nii.gz")
        
        
        seg_masks = {
            "gm":  to_ants(gm_mask),
            "wm":  to_ants(wm_mask),
            "csf": to_ants(csf_mask),
            "wm_eroded": to_ants(wm_eroded),
            "csf_eroded": to_ants(csf_eroded),
            
        }
        
        return seg_masks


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
            
