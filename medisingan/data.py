import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
import os
from typing import List, Tuple, Optional
from pathlib import Path
import json

class MedicalImageDataset:
    """Dataset class for loading medical images."""
    
    def __init__(self, dataset_name: str, data_dir: str, image_size: int = 224):
        self.dataset_name = dataset_name
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.images = self._load_images()
        
    def _load_images(self) -> List[np.ndarray]:
        """Load images from dataset directory."""
        images = []
        
        if self.dataset_name == "mhist":
            # Load MHIST histopathology images
            image_paths = list(self.data_dir.glob("*.png"))
            print(f"Found {len(image_paths)} MHIST images")
            
        elif self.dataset_name == "brain_tumor":
            # Load brain tumor MRI images
            image_paths = list(self.data_dir.glob("*.jpg")) + list(self.data_dir.glob("*.png"))
            print(f"Found {len(image_paths)} brain tumor images")
            
        elif self.dataset_name == "oasis":
            # Load OASIS MRI images (NIFTI format would need nibabel)
            image_paths = list(self.data_dir.glob("*.png")) + list(self.data_dir.glob("*.jpg"))
            print(f"Found {len(image_paths)} OASIS images")
            
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
        
        if not image_paths:
            print(f"Warning: No images found in {self.data_dir}. Creating synthetic data for demo.")
            return []
            
        # Load and preprocess images
        for img_path in image_paths[:100]:  # Limit for demo
            try:
                img = self._load_single_image(img_path)
                if img is not None:
                    images.append(img)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                continue
                
        print(f"Successfully loaded {len(images)} images")
        return images
    
    def _load_single_image(self, img_path: Path) -> Optional[np.ndarray]:
        """Load and preprocess a single image."""
        if self.dataset_name in ["mhist", "brain_tumor"]:
            img = Image.open(img_path).convert('RGB')
            img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
            img_array = np.array(img) / 255.0 * 2 - 1  # Normalize to [-1, 1]
            return img_array
            
        elif self.dataset_name == "oasis":
            # For OASIS NIFTI files, this would require nibabel
            # For now, handle as regular images
            try:
                img = Image.open(img_path).convert('L')  # Grayscale for MRI
                img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
                img_array = np.array(img) / 255.0 * 2 - 1
                # Convert to 3-channel for consistency
                img_array = np.stack([img_array, img_array, img_array], axis=-1)
                return img_array
            except:
                return None
        
        return None
    
    def get_random_image(self, key: jax.random.PRNGKey) -> np.ndarray:
        """Get a random image from the dataset."""
        if not self.images:
            # Create synthetic medical-like image for demo
            return self._create_synthetic_medical_image(key)
        
        idx = jax.random.randint(key, (), 0, len(self.images))
        return jnp.array(self.images[idx])
    
    def _create_synthetic_medical_image(self, key: jax.random.PRNGKey) -> jnp.ndarray:
        """Create synthetic medical-like images for demonstration."""
        img = jax.random.normal(key, (self.image_size, self.image_size, 3)) * 0.1
        
        if self.dataset_name == "mhist":
            # Histopathology-like pattern
            x, y = jnp.meshgrid(jnp.linspace(0, 10, self.image_size), 
                               jnp.linspace(0, 10, self.image_size))
            cellular_pattern = jnp.sin(x * 8) * jnp.cos(y * 6) * 0.3
            tissue_pattern = jnp.sin(x * 12) * jnp.sin(y * 12) * 0.2
            
            img = img.at[:, :, 0].add(cellular_pattern)  # Red channel
            img = img.at[:, :, 1].add(tissue_pattern * 0.8)  # Green channel
            img = img.at[:, :, 2].add((cellular_pattern + tissue_pattern) * 0.6)
            
        elif self.dataset_name == "brain_tumor":
            # Brain MRI-like pattern
            center_x, center_y = self.image_size // 2, self.image_size // 2
            x, y = jnp.meshgrid(jnp.arange(self.image_size), jnp.arange(self.image_size))
            
            # Brain outline
            brain_mask = ((x - center_x)**2 + (y - center_y)**2) < (self.image_size // 3)**2
            
            # Tumor region
            tumor_x, tumor_y = center_x + 20, center_y + 15
            tumor_mask = ((x - tumor_x)**2 + (y - tumor_y)**2) < 400
            
            img = jnp.where(brain_mask[..., None], img + 0.4, img - 0.3)
            img = jnp.where(tumor_mask[..., None], img + 0.6, img)
            
        elif self.dataset_name == "oasis":
            # Standard brain MRI pattern
            center_x, center_y = self.image_size // 2, self.image_size // 2
            x, y = jnp.meshgrid(jnp.arange(self.image_size), jnp.arange(self.image_size))
            brain_mask = ((x - center_x)**2 + (y - center_y)**2) < (self.image_size // 2.5)**2
            
            # Brain tissue patterns
            gray_matter = jnp.sin(x * 0.1) * jnp.cos(y * 0.1) * 0.3
            white_matter = jnp.cos(x * 0.05) * jnp.sin(y * 0.05) * 0.2
            
            img = jnp.where(brain_mask[..., None], img + gray_matter[..., None] + white_matter[..., None], img)
        
        return jnp.clip(img, -1, 1)

def create_image_pyramid(image: jnp.ndarray, 
                        num_scales: int = 8, 
                        scale_factor: float = 0.75,
                        min_size: int = 32) -> List[jnp.ndarray]:
    """
    Create multi-scale pyramid of the input image.
    
    Args:
        image: Input image tensor
        num_scales: Number of scales in pyramid
        scale_factor: Downsampling factor between scales
        min_size: Minimum image size
        
    Returns:
        List of images from coarse to fine scale
    """
    pyramid = []
    current_img = image
    
    # Calculate sizes for all scales
    sizes = []
    h, w = current_img.shape[:2]
    for i in range(num_scales):
        if i == 0:
            sizes.append((h, w))
        else:
            new_h, new_w = int(h * (scale_factor ** i)), int(w * (scale_factor ** i))
            new_h, new_w = max(min_size, new_h), max(min_size, new_w)
            sizes.append((new_h, new_w))
    
    # Create pyramid from finest to coarsest
    for i, (new_h, new_w) in enumerate(reversed(sizes)):
        if i == 0:
            # Finest scale is original image
            resized_img = current_img
        else:
            # Resize image
            resized_img = jax.image.resize(
                current_img, (new_h, new_w, current_img.shape[-1]), 
                method='bilinear'
            )
        
        pyramid.insert(0, resized_img)  # Insert at beginning for coarse-to-fine order
    
    return pyramid

def create_noise_pyramid(image_pyramid: List[jnp.ndarray], 
                        key: jax.random.PRNGKey,
                        noise_std: float = 1.0) -> List[jnp.ndarray]:
    """
    Create noise pyramid matching the image pyramid dimensions.
    
    Args:
        image_pyramid: List of images at different scales
        key: Random key for noise generation
        noise_std: Standard deviation of noise
        
    Returns:
        List of noise tensors matching image pyramid dimensions
    """
    noise_pyramid = []
    
    for i, img in enumerate(image_pyramid):
        key, subkey = jax.random.split(key)
        noise_shape = img.shape
        noise = jax.random.normal(subkey, noise_shape) * noise_std
        noise_pyramid.append(noise)
        
    return noise_pyramid

def resize_image_to_scale(image: jnp.ndarray, target_size: Tuple[int, int]) -> jnp.ndarray:
    """
    Resize image to target size using bilinear interpolation.
    
    Args:
        image: Input image tensor
        target_size: Target (height, width)
        
    Returns:
        Resized image tensor
    """
    target_h, target_w = target_size
    return jax.image.resize(
        image, (target_h, target_w, image.shape[-1]), 
        method='bilinear'
    )

def normalize_medical_image(image: np.ndarray, modality: str = "general") -> np.ndarray:
    """
    Apply modality-specific normalization to medical images.
    
    Args:
        image: Input image array
        modality: Medical modality type
        
    Returns:
        Normalized image array
    """
    if modality == "mri":
        # MRI-specific normalization
        image = np.clip(image, np.percentile(image, 1), np.percentile(image, 99))
        image = (image - np.mean(image)) / (np.std(image) + 1e-8)
        image = np.tanh(image)  # Soft clipping
        
    elif modality == "histopathology":
        # Histopathology normalization
        image = image / 255.0 if image.max() > 1 else image
        image = image * 2 - 1  # Scale to [-1, 1]
        
    else:
        # General normalization
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = image * 2 - 1  # Scale to [-1, 1]
    
    return image

def augment_medical_image(image: jnp.ndarray, key: jax.random.PRNGKey, 
                         augmentation_config: dict) -> jnp.ndarray:
    """
    Apply medical-safe image augmentations.
    
    Args:
        image: Input medical image
        key: Random key for augmentation
        augmentation_config: Configuration for augmentations
        
    Returns:
        Augmented image
    """
    if not augmentation_config.get('enabled', False):
        return image
    
    # Brightness adjustment (medical-safe range)
    if augmentation_config.get('brightness', False):
        key, subkey = jax.random.split(key)
        brightness_factor = jax.random.uniform(subkey, (), minval=0.9, maxval=1.1)
        image = image * brightness_factor
    
    # Contrast adjustment
    if augmentation_config.get('contrast', False):
        key, subkey = jax.random.split(key)
        contrast_factor = jax.random.uniform(subkey, (), minval=0.95, maxval=1.05)
        mean = jnp.mean(image)
        image = (image - mean) * contrast_factor + mean
    
    # Small rotation (medical images should preserve orientation)
    if augmentation_config.get('rotation', False):
        key, subkey = jax.random.split(key)
        angle = jax.random.uniform(subkey, (), minval=-5.0, maxval=5.0)  # ±5 degrees
        # Rotation implementation would go here
        pass
    
    return jnp.clip(image, -1, 1)

def save_image_pyramid(pyramid: List[jnp.ndarray], output_dir: str, prefix: str = "scale"):
    """
    Save image pyramid to disk for visualization.
    
    Args:
        pyramid: List of images at different scales
        output_dir: Output directory
        prefix: Filename prefix
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for i, img in enumerate(pyramid):
        # Convert from [-1, 1] to [0, 255]
        img_uint8 = ((jnp.array(img) + 1) * 127.5).astype(jnp.uint8)
        img_pil = Image.fromarray(np.array(img_uint8))
        
        filename = f"{prefix}_{i:02d}_{img.shape[0]}x{img.shape[1]}.png"
        img_pil.save(output_path / filename)
    
    print(f"Saved {len(pyramid)} images to {output_path}")

def create_medical_dataset_config(dataset_name: str) -> dict:
    """Create dataset-specific configuration."""
    configs = {
        "mhist": {
            "image_size": 224,
            "num_channels": 3,
            "file_extensions": [".png"],
            "normalization": "histopathology",
            "augmentation": {
                "enabled": True,
                "brightness": True,
                "contrast": True,
                "rotation": False  # Preserve tissue orientation
            }
        },
        "brain_tumor": {
            "image_size": 224,
            "num_channels": 3,
            "file_extensions": [".jpg", ".png"],
            "normalization": "mri",
            "augmentation": {
                "enabled": True,
                "brightness": True,
                "contrast": True,
                "rotation": True  # Small rotations OK for brain images
            }
        },
        "oasis": {
            "image_size": 256,
            "num_channels": 1,  # Grayscale MRI
            "file_extensions": [".nii.gz", ".nii", ".png", ".jpg"],
            "normalization": "mri",
            "augmentation": {
                "enabled": False,  # Preserve medical accuracy
                "brightness": False,
                "contrast": False,
                "rotation": False
            }
        }
    }
    
    return configs.get(dataset_name, configs["mhist"])