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
from typing import Tuple
from scipy.stats import gamma
try:
    import ants
    from nilearn import plotting
except ImportError:  # pragma: no cover
    ants = None
    plotting = None
from scipy.spatial.transform import Rotation

from utils.saving_utils import save_pickle
from utils.error_handling import ErrorHandler

from core.config import config
from core.experiment import Timeline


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
          - Saves final mask for use on all subsequent volumes.
        Returns: tuple (img_vol, preproc_state_dict)
        """
        
        try:
            self._log_info("[PROC] Initialising fMRI preprocessing...")
            
            # Prepare debug/QA dir
            self.debug_dir = experiment_folder or base_dir
            
            # make the first volume an ants object for saving
            epi_first_vol = ants.from_numpy(brain, direction=config.direction, spacing=config.epi_spacing)
            
            # Save the native reference for clarity/QA
            ants.image_write(epi_first_vol, os.path.join(self.debug_dir, "native_first_vol.nii.gz"))
            
            mask_setting = getattr(config, "mask_file", None)
            self.whole_brain = str(mask_setting).lower() == "none"
            self.mask_img_name = None if self.whole_brain else self._resolve_image(mask_setting, os.path.join(base_dir, 'Data', 'mask'))
            self.stand_img_name = self._resolve_image(getattr(config, "reference_image", None), os.path.join(base_dir, 'Data', 'standardImage'))
            self._log_info(f"[PROC] mask {self.mask_img_name}; reference image {self.stand_img_name}")
            
            # Save a QA of the skull-stripped volume (mask applied)
            stripped_native = epi_first_vol #* brain_mask_img
            ants.image_write(stripped_native, os.path.join(self.debug_dir, "first_vol_stripped.nii.gz"))
            
            # ----------------------------------------------------------------
            # 2. Register standard parcel mask into native skull stripped space
            # ----------------------------------------------------------------
            if getattr(self, "whole_brain", False):
                brain_np = stripped_native.numpy()
                initial_vol = ants.from_numpy(brain_np, spacing=config.epi_spacing, direction=config.direction)
                parcel_in_native = ants.get_mask(initial_vol)
                ants.image_write(initial_vol, os.path.join(self.debug_dir, "native_reference.nii.gz"))
                ants.image_write(parcel_in_native, os.path.join(self.debug_dir, "mask_in_native_space.nii.gz"))
                self._log_info("[PROC] mask none: voxel-wise over the brain")
            else:
                parcel_in_native, initial_vol = self._initialise_mask_in_native_space(
                    base_directory=base_dir,
                    brain=stripped_native.numpy(),
                    mask_name=self.mask_img_name,
                    standard_name=self.stand_img_name,
                    save_dir=self.debug_dir
                )
            
            # ----------------------------------------------------------------
            # 3. Apply brain mask to parcel mask to be sure of no overhang
            # ----------------------------------------------------------------
            self._log_info("[PROC] Combining brain mask with parcel mask...")
            parcel_brain_native = parcel_in_native.numpy()# * brain_mask_np
            parcel_brain_native_img = ants.from_numpy(
                parcel_brain_native,
                spacing=parcel_in_native.spacing,
                direction=parcel_in_native.direction
            )
            
            # Log information about the combined mask
            self._log_debug(f"[PROC] Combined parcel_brain_native shape: {parcel_brain_native.shape}")
            self._log_debug(f"[PROC] Combined mask min/max values: {parcel_brain_native.min()}/{parcel_brain_native.max()}")
            
            unique_labels = np.unique(parcel_brain_native)
            self._log_debug(f"[PROC] Number of unique parcels (including 0): {len(unique_labels)}, unique values: {unique_labels}")

            # save out parcel mask in native space
            #ants.image_write(brain_mask_img, os.path.join(debug_dir, "brain_mask_native.nii.gz"))
            ants.image_write(parcel_brain_native_img, os.path.join(self.debug_dir, "parcel_brain_mask_native.nii.gz"))
            self._log_info("[PROC] Saved brain and combined parcel masks in debug_registration/")
            
            # Save PNG overlay for QA
            png_path = os.path.join(self.debug_dir, "parcel_brain_mask_overlay.png")
            display = plotting.plot_roi(
                roi_img=os.path.join(self.debug_dir, "parcel_brain_mask_native.nii.gz"),
                bg_img=os.path.join(self.debug_dir, "native_reference.nii.gz"),
                title="Parcel + Brain Mask Overlay",
                display_mode='ortho',
                draw_cross=False,
                cmap='tab20'
            )
            
            display.savefig(png_path)
            display.close()
            self._log_info(f"[PROC] Saved mask overlay PNG: {png_path}")
            
            # Register to standard space for ROI extraction
            standard_img = ants.image_read(self.stand_img_name)
            
            native_to_standard_reg = self._register_and_align_image(stripped_native.numpy(), standard_img, init_flag=1)
            
            save_pickle(native_to_standard_reg['fwdtransforms'],'native_to_standard_fwd', self.debug_dir)
            
            
            self.mask_type = "voxels" if getattr(self, "whole_brain", False) else self._detect_mask_type(parcel_brain_native_img)
            voxel_grid = None
            if self.mask_type == "voxels":
                voxel_grid = whole_brain_grid(parcel_brain_native_img.numpy() > 0, list(parcel_brain_native_img.spacing),
                                              float(getattr(config, "voxel_size_mm", 4.0) or 4.0))
                self._log_info(f"[PROC] voxel-wise: factor {voxel_grid['factor']} -> {voxel_grid['n']} voxels "
                               f"at {voxel_grid['size_mm']} mm")
            
            # ----------------------------------------------------------------
            # Optional SynthSeg segmentation (GM/WM/CSF; the paper's optional path)
            # ----------------------------------------------------------------
            synthseg_masks = None
            if getattr(config, "synthseg", False):
                synthseg_masks = self._synthseg_masks(brain, epi_first_vol)
            
            # Save all necessary state for subsequent volumes
            preproc_state = {
                "native_space_ref": stripped_native,
                "parcel_brain_mask_native": parcel_brain_native_img,
                "mask_img_name": self.mask_img_name,
                "mask_type":self.mask_type,
                "voxel_grid": voxel_grid,
                "stand_img_name": self.stand_img_name,
                "native_to_standard_transform": native_to_standard_reg,
                "synthseg_masks": synthseg_masks,
                "wm_csf_means": [],
            }
            
            masked_img_vol = self._apply_mask(initial_vol, preproc_state)
            
            self._log_info("[PROC] fMRI preprocessing initialised successfully")
            return masked_img_vol, preproc_state
        except Exception as e:
            self.error_handler.log_critical(e, "fMRI initialisation")
            raise

    # -------------------------------------------------------------------------
    # OPTIONAL SYTHSEG SEGMENTATION (first volume)
    # -------------------------------------------------------------------------
    def _synthseg_masks(self, brain: np.ndarray, epi_first_vol) -> dict:
        """Segment the first EPI volume into GM / WM / CSF with SynthSeg.

        WM and CSF masks are eroded (scipy binary erosion, one iteration) so
        the three masks do not overlap, as the paper describes. Masks are saved
        to the debug dir for QA and returned as boolean arrays in native space,
        ready for the per-volume nuisance means used in the GLM downstream.
        """
        from processing.synthseg import SynthSegSegmenter, erode_mask
        self._log_info("[PROC] Optional SynthSeg segmentation of the first EPI volume...")
        masks = SynthSegSegmenter().segment(brain)
        masks = {k: np.asarray(v, bool) for k, v in masks.items()}
        masks["wm"] = erode_mask(masks["wm"], iterations=1)
        masks["csf"] = erode_mask(masks["csf"], iterations=1)
        for key in ("gm", "wm", "csf"):
            img = ants.from_numpy(masks[key].astype(np.uint8),
                                  spacing=epi_first_vol.spacing, direction=epi_first_vol.direction)
            ants.image_write(img, os.path.join(self.debug_dir, f"synthseg_{key}.nii.gz"))
        self._log_info("[PROC] SynthSeg GM/WM/CSF masks saved (WM/CSF eroded)")
        return masks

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
            moving = ants.from_numpy(raw_data, spacing=native_space_ref.spacing, direction=native_space_ref.direction)
            
            # apply the computed transform
            vol_in_native = ants.apply_transforms(
                fixed=native_space_ref,
                moving=moving,
                transformlist=registration['invtransforms'],
                interpolator='nearestNeighbor'
            )
            
            vol_registered = vol_in_native.numpy()
            
            # optional SynthSeg nuisance means (WM/CSF regressors for the GLM downstream)
            synthseg_masks = preproc_state.get("synthseg_masks")
            if synthseg_masks:
                means = preproc_state.setdefault("wm_csf_means", [])
                means.append([float(vol_registered[synthseg_masks["wm"]].mean()),
                              float(vol_registered[synthseg_masks["csf"]].mean())])
            
            # Apply mask and return final volume
            masked_vol = self._apply_mask(vol_registered, preproc_state)
            self.logger.info(f"[PROC] fMRI preprocessing completed on volume with output shape {masked_vol.shape}" )
            
            return masked_vol, motion_params
        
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
                spacing=fixed_epi.spacing,
                direction=fixed_epi.direction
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
    def _apply_mask(self, volume_in: np.ndarray, preproc_state: dict) -> np.ndarray:
        """
        Apply a mask to the volume.
        Supports both binary masks and parcellation masks.
        Always returns the mask as a flattened 1D array, 
        either voxels or parcels depending on the mask type.
        """
        
        try:
            self.logger.debug(f"[MASK] Input volume shape: {volume_in.shape}")
            
            in_flattened = volume_in.flatten().reshape(-1, 1)
            self.logger.debug(f"[MASK] Flattened input volume shape: {in_flattened.shape}")
            
            mask = preproc_state["parcel_brain_mask_native"]
            mask_as_array = mask.numpy()
            mask_flattened = mask_as_array.flatten().reshape(-1, 1)
            
            self.logger.debug(f"[MASK] Mask shape: {mask_as_array.shape}, Flattened mask shape: {mask_flattened.shape}")
            
            if preproc_state["mask_type"] == 'voxels':
                masked_volume_flat = whole_brain_sample(volume_in, preproc_state["voxel_grid"]).reshape(-1, 1)
                self.logger.debug(f"[MASK] voxel-wise: {masked_volume_flat.shape[0]} voxels")
            elif preproc_state["mask_type"] == 'roi':
                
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


    def _initialise_mask_in_native_space(
            self, 
            base_directory: str, 
            brain: np.ndarray, 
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
                mask_img = ants.image_read(mask_name)

                # Resample mask to match EPI spacing
                mask_img = ants.resample_image(mask_img, config.epi_spacing)

                # Load standard image
                standard_img = ants.image_read(standard_name)

                # Convert brain to ANTs image (native space)
                initial_volume = ants.from_numpy(brain, spacing=config.epi_spacing, direction=config.direction)
                
                # 2. deformable registration (fine alignment)
                self._log_info("Performing deformable registration...")
                deform_reg = ants.registration(
                    fixed=initial_volume,
                    moving=standard_img,
                    type_of_transform='SyNRA'
                )
                
                # Warp the mask using the same transforms (standard → native)
                maskWarped = ants.apply_transforms(
                    fixed=initial_volume,
                    moving=mask_img,
                    transformlist=deform_reg['fwdtransforms'],  # standard → native
                    interpolator='nearestNeighbor'
                )
                
                # Save outputs
                native_img_path = os.path.join(save_dir, "native_reference.nii.gz")
                mask_img_path_out = os.path.join(save_dir, "mask_in_native_space.nii.gz")
                ants.image_write(initial_volume, native_img_path)
                ants.image_write(maskWarped, mask_img_path_out)
                
                self._log_info(f"Saved native reference: {native_img_path}")
                self._log_info(f"Saved warped mask: {mask_img_path_out}")
                
                # Save overlay for QA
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
                
                
                return maskWarped, initial_volume
            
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

    # -------------------------------------------------------------------------
    # UTILS
    # -------------------------------------------------------------------------
    def _resolve_image(self, name, folder: str) -> str:
        if name:
            path = name if os.path.isabs(name) else os.path.join(folder, name)
            if not os.path.exists(path):
                path2 = os.path.join(config.base_dir, name)
                if os.path.exists(path2):
                    path = path2
                else:
                    raise FileNotFoundError(f"image {name!r} not found in {folder} or under {config.base_dir}")
            return path
        return os.path.join(folder, self._folder_image_checker(folder))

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
            


def spm_hrf(tr: float, oversampling: int = 16, time_length: float = 32.0) -> np.ndarray:
    """Canonical SPM double-gamma HRF, peak normalised to 1."""
    dt = tr / oversampling
    time = np.arange(0, time_length, dt)
    hrf = gamma.pdf(time, 6) - gamma.pdf(time, 16) / 6
    return hrf / np.max(hrf)


def _polynomial_drift(n_timepoints: int, degree: int):
    t = np.linspace(-1.0, 1.0, n_timepoints)
    cols = [t ** d for d in range(degree + 1)]
    return np.column_stack(cols), [f"poly{d}" for d in range(degree + 1)]


def block_design(timeline: Timeline, tr: float, drift_poly_degree: int = 2, standardize: bool = True):
    n = timeline.n_samples(tr)
    stim = np.zeros(n)
    for onset in timeline.onsets:
        idx = int(round(onset / tr))
        if idx < n:
            stim[idx] = 1.0
    task_reg = np.convolve(stim, spm_hrf(tr))[:n].reshape(-1, 1)
    cols, names = [task_reg], ["task_hrf"]
    if drift_poly_degree >= 0:
        drift, drift_names = _polynomial_drift(n, drift_poly_degree)
        if standardize and drift.shape[1] > 1:
            stds = drift[:, 1:].std(axis=0, ddof=1)
            stds[stds == 0] = 1.0
            drift[:, 1:] = (drift[:, 1:] - drift[:, 1:].mean(axis=0)) / stds
        cols.append(drift)
        names.extend(drift_names)
    X = np.hstack(cols)
    if standardize:
        X[:, 0] = (X[:, 0] - X[:, 0].mean()) / (X[:, 0].std(ddof=1) or 1.0)
    return X, names


def level_regressor(timeline: Timeline, tr: float) -> np.ndarray:
    """The block's expected BOLD time course."""
    n = timeline.n_samples(tr)
    box = np.zeros(n)
    for onset, dur in zip(timeline.onsets, timeline.durations):
        a = int(round(onset / tr)); b = int(round((onset + dur) / tr))
        box[a:max(b, a + 1)] = 1.0
    hrf = spm_hrf(tr, oversampling=1)
    reg = np.convolve(box, hrf)[:n]
    peak = float(np.max(np.abs(reg)))
    return reg / peak if peak > 0 else reg


def whole_brain_grid(brain: np.ndarray, spacing, size_mm: float = 4.0) -> dict:
    """The sampling grid for mask none."""
    brain = np.asarray(brain, bool)
    f = max(1, int(round(float(size_mm) / float(min(spacing)))))
    frac = _block_mean(brain.astype(np.float32), f)
    keep = frac >= 0.5
    return {"factor": f, "keep": keep, "n": int(keep.sum()), "size_mm": round(f * float(min(spacing)), 2)}


def _block_mean(vol: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return vol.astype(np.float32)
    sh = [(n // f) * f for n in vol.shape]
    v = vol[:sh[0], :sh[1], :sh[2]].astype(np.float32)
    return v.reshape(sh[0] // f, f, sh[1] // f, f, sh[2] // f, f).mean(axis=(1, 3, 5))


def whole_brain_sample(volume: np.ndarray, grid: dict) -> np.ndarray:
    """One value per kept voxel of the grid (float32), in a fixed order."""
    if hasattr(volume, "numpy"):
        volume = volume.numpy()
    return _block_mean(np.asarray(volume), grid["factor"])[grid["keep"]]


def block_regressor(timeline: Timeline, tr: float, standardize: bool = True) -> np.ndarray:
    """Per-block task regressor. standardize=True is the paper's (z-scored within the block, so it
    carries little of the block level); False gives the unscaled level regressor."""
    if standardize:
        return block_design(timeline, tr, standardize=True)[0][:, 0]
    return level_regressor(timeline, tr)
