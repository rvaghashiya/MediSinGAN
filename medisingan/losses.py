import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Callable, Any, List

def adversarial_loss_d(d_real: jnp.ndarray, d_fake: jnp.ndarray) -> jnp.ndarray:
    """
    Discriminator adversarial loss using WGAN-GP formulation.
    
    Args:
        d_real: Discriminator output on real images
        d_fake: Discriminator output on fake images
        
    Returns:
        Discriminator loss (minimize)
    """
    return jnp.mean(d_fake) - jnp.mean(d_real)

def adversarial_loss_g(d_fake: jnp.ndarray) -> jnp.ndarray:
    """
    Generator adversarial loss.
    
    Args:
        d_fake: Discriminator output on generated images
        
    Returns:
        Generator adversarial loss (minimize)
    """
    return -jnp.mean(d_fake)

def reconstruction_loss(real: jnp.ndarray, fake: jnp.ndarray) -> jnp.ndarray:
    """
    L2 reconstruction loss between real and generated images.
    
    Args:
        real: Real image tensor
        fake: Generated image tensor
        
    Returns:
        Mean squared error loss
    """
    return jnp.mean((real - fake) ** 2)

def gradient_penalty(discriminator: nn.Module, 
                    params: Any, 
                    real: jnp.ndarray, 
                    fake: jnp.ndarray, 
                    key: jax.random.PRNGKey, 
                    lambda_gp: float = 10.0) -> jnp.ndarray:
    """
    Compute gradient penalty for WGAN-GP.
    
    Args:
        discriminator: Discriminator model
        params: Discriminator parameters
        real: Real images batch
        fake: Generated images batch
        key: Random key for interpolation
        lambda_gp: Gradient penalty weight
        
    Returns:
        Gradient penalty loss term
    """
    batch_size = real.shape[0]
    
    # Sample random interpolation factor
    alpha = jax.random.uniform(key, (batch_size, 1, 1, 1))
    
    # Create interpolated images
    interpolated = alpha * real + (1 - alpha) * fake
    
    # Compute gradients of discriminator w.r.t. interpolated images
    def d_interpolated_fn(x):
        d_out = discriminator.apply(params, x, train=True)
        return jnp.sum(d_out)
    
    grad_fn = jax.grad(d_interpolated_fn)
    gradients = jax.vmap(grad_fn)(interpolated)
    
    # Compute gradient norm
    grad_norm = jnp.sqrt(jnp.sum(gradients ** 2, axis=(1, 2, 3)) + 1e-12)
    
    # Gradient penalty
    penalty = jnp.mean((grad_norm - 1.0) ** 2)
    
    return lambda_gp * penalty

def total_generator_loss(real_pyramid: List[jnp.ndarray], 
                        fake_pyramid: List[jnp.ndarray], 
                        d_fake: jnp.ndarray, 
                        alpha: float = 10.0,
                        scale: int = 0) -> jnp.ndarray:
    """
    Combined generator loss with adversarial and reconstruction terms.
    
    Args:
        real_pyramid: List of real images at different scales
        fake_pyramid: List of generated images at different scales
        d_fake: Discriminator output on fake images
        alpha: Reconstruction loss weight
        scale: Current training scale
        
    Returns:
        Total generator loss
    """
    # Adversarial loss
    adv_loss = adversarial_loss_g(d_fake)
    
    # Reconstruction loss (only for current scale)
    rec_loss = reconstruction_loss(real_pyramid[scale], fake_pyramid[scale])
    
    return adv_loss + alpha * rec_loss

def total_discriminator_loss(d_real: jnp.ndarray, 
                           d_fake: jnp.ndarray,
                           gp_loss: jnp.ndarray) -> jnp.ndarray:
    """
    Combined discriminator loss with gradient penalty.
    
    Args:
        d_real: Discriminator output on real images
        d_fake: Discriminator output on fake images
        gp_loss: Gradient penalty term
        
    Returns:
        Total discriminator loss
    """
    return adversarial_loss_d(d_real, d_fake) + gp_loss

def perceptual_loss(real: jnp.ndarray, fake: jnp.ndarray, 
                   feature_extractor: Optional[nn.Module] = None) -> jnp.ndarray:
    """
    Perceptual loss using feature matching (optional enhancement).
    
    Args:
        real: Real image tensor
        fake: Generated image tensor  
        feature_extractor: Pre-trained feature extractor (e.g., VGG)
        
    Returns:
        Perceptual loss value
    """
    if feature_extractor is None:
        # Fallback to pixel-level loss if no feature extractor provided
        return reconstruction_loss(real, fake)
    
    # Extract features from real and fake images
    real_features = feature_extractor(real)
    fake_features = feature_extractor(fake)
    
    # Compute feature matching loss
    return jnp.mean((real_features - fake_features) ** 2)

def medical_consistency_loss(real: jnp.ndarray, fake: jnp.ndarray, 
                           preserve_anatomy: bool = True) -> jnp.ndarray:
    """
    Medical-specific consistency loss to preserve anatomical structures.
    
    Args:
        real: Real medical image
        fake: Generated medical image
        preserve_anatomy: Whether to enforce anatomical consistency
        
    Returns:
        Medical consistency loss
    """
    if not preserve_anatomy:
        return 0.0
    
    # Compute edge-preserving loss using Sobel filters
    def sobel_edges(image):
        # Sobel filters for edge detection
        sobel_x = jnp.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=jnp.float32)
        sobel_y = jnp.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=jnp.float32)
        
        # Apply Sobel filters to grayscale version
        gray = jnp.mean(image, axis=-1, keepdims=True)
        
        # Convolve with Sobel kernels (simplified implementation)
        edges_x = jnp.abs(jnp.diff(gray, axis=1))
        edges_y = jnp.abs(jnp.diff(gray, axis=2))
        
        return edges_x + edges_y
    
    real_edges = sobel_edges(real)
    fake_edges = sobel_edges(fake)
    
    # Edge consistency loss
    edge_loss = jnp.mean((real_edges - fake_edges) ** 2)
    
    return edge_loss

def compute_loss_metrics(real_pyramid: List[jnp.ndarray],
                        fake_pyramid: List[jnp.ndarray],
                        d_real: jnp.ndarray,
                        d_fake: jnp.ndarray,
                        gp_loss: jnp.ndarray,
                        alpha: float,
                        scale: int) -> dict:
    """
    Compute comprehensive loss metrics for logging.
    
    Args:
        real_pyramid: Real image pyramid
        fake_pyramid: Generated image pyramid
        d_real: Discriminator output on real images
        d_fake: Discriminator output on fake images
        gp_loss: Gradient penalty
        alpha: Reconstruction weight
        scale: Current scale
        
    Returns:
        Dictionary of loss metrics
    """
    # Individual loss components
    adv_loss_g = adversarial_loss_g(d_fake)
    adv_loss_d = adversarial_loss_d(d_real, d_fake)
    rec_loss = reconstruction_loss(real_pyramid[scale], fake_pyramid[scale])
    
    # Total losses
    total_g_loss = total_generator_loss(real_pyramid, fake_pyramid, d_fake, alpha, scale)
    total_d_loss = total_discriminator_loss(d_real, d_fake, gp_loss)
    
    # Discriminator statistics
    d_real_mean = jnp.mean(d_real)
    d_fake_mean = jnp.mean(d_fake)
    
    return {
        'g_loss': total_g_loss,
        'd_loss': total_d_loss,
        'adv_loss_g': adv_loss_g,
        'adv_loss_d': adv_loss_d,
        'rec_loss': rec_loss,
        'gp_loss': gp_loss,
        'd_real_mean': d_real_mean,
        'd_fake_mean': d_fake_mean,
        'rec_weight': alpha,
        'scale': scale
    }

# Loss function factories for different medical applications
def get_histopathology_loss_config():
    """Get loss configuration optimized for histopathology images."""
    return {
        'alpha': 10.0,
        'lambda_gp': 0.1,
        'use_perceptual_loss': False,
        'preserve_cellular_structure': True
    }

def get_mri_loss_config():
    """Get loss configuration optimized for MRI images."""
    return {
        'alpha': 15.0,
        'lambda_gp': 0.1,
        'use_perceptual_loss': True,
        'preserve_anatomy': True
    }

def get_brain_tumor_loss_config():
    """Get loss configuration optimized for brain tumor images."""
    return {
        'alpha': 15.0,
        'lambda_gp': 0.1,
        'use_perceptual_loss': True,
        'preserve_anatomy': True,
        'tumor_region_weight': 1.5
    }