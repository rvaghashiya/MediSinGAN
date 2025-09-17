import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Sequence, Optional, List

class ConvBlock(nn.Module):
    """Convolutional block with BatchNorm and LeakyReLU."""
    channels: int
    kernel_size: int = 3
    stride: int = 1
    padding: int = 1
    use_bias: bool = True
    
    @nn.compact
    def __call__(self, x, train: bool = True):
        x = nn.Conv(
            features=self.channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=self.padding,
            use_bias=self.use_bias
        )(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        return x

class Generator(nn.Module):
    """SinGAN Generator network."""
    channels: int = 32
    num_layers: int = 5
    kernel_size: int = 3
    
    @nn.compact
    def __call__(self, x, z, train: bool = True):
        """
        Args:
            x: Previous scale generated image (or None for first scale)
            z: Noise tensor matching current scale dimensions
            train: Training mode flag
        """
        # If x is None (first scale), use only noise
        if x is None:
            input_tensor = z
        else:
            # Concatenate upsampled previous scale with noise
            input_tensor = jnp.concatenate([x, z], axis=-1)
        
        # Initial convolution
        x = ConvBlock(
            channels=self.channels,
            kernel_size=self.kernel_size,
            padding=1
        )(input_tensor, train)
        
        # Hidden layers
        for _ in range(self.num_layers - 2):
            x = ConvBlock(
                channels=self.channels,
                kernel_size=self.kernel_size,
                padding=1
            )(x, train)
        
        # Output layer
        x = nn.Conv(
            features=3,  # RGB output
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(1, 1),
            padding=1
        )(x)
        x = nn.tanh(x)
        
        return x

class DiscriminatorBlock(nn.Module):
    """Discriminator block with convolution and normalization."""
    channels: int
    kernel_size: int = 3
    stride: int = 1
    padding: int = 1
    
    @nn.compact
    def __call__(self, x, train: bool = True):
        x = nn.Conv(
            features=self.channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=self.padding
        )(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = nn.leaky_relu(x, negative_slope=0.2)
        return x

class Discriminator(nn.Module):
    """SinGAN Discriminator network."""
    channels: int = 32
    num_layers: int = 5
    kernel_size: int = 3
    
    @nn.compact
    def __call__(self, x, train: bool = True):
        """
        Args:
            x: Input image tensor
            train: Training mode flag
        """
        # Progressive downsampling
        for i in range(self.num_layers - 1):
            channels = min(self.channels * (2 ** i), 512)
            stride = 2 if i < 3 else 1  # First 3 layers use stride 2
            
            x = DiscriminatorBlock(
                channels=channels,
                kernel_size=self.kernel_size,
                stride=stride,
                padding=1
            )(x, train)
        
        # Final classification layer
        x = nn.Conv(
            features=1,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(1, 1),
            padding=1
        )(x)
        
        return x

class GeneratorPyramid(nn.Module):
    """Multi-scale generator pyramid."""
    num_scales: int = 8
    channels: int = 32
    num_layers: int = 5
    
    def setup(self):
        self.generators = [
            Generator(
                channels=self.channels,
                num_layers=self.num_layers
            )
            for _ in range(self.num_scales)
        ]
        
    def __call__(self, noise_pyramid: List[jnp.ndarray], 
                 real_pyramid: Optional[List[jnp.ndarray]] = None, 
                 train: bool = True, 
                 scale: int = 0):
        """
        Generate images at multiple scales.
        
        Args:
            noise_pyramid: List of noise tensors for each scale
            real_pyramid: List of real images for each scale (for reconstruction)
            train: Training mode flag
            scale: Current maximum scale to generate
        
        Returns:
            List of generated images for scales 0 to scale
        """
        generated_images = []
        
        for i in range(scale + 1):
            if i == 0:
                # First scale: generate from noise only
                gen_input = None
            else:
                # Upsample previous generated image to current scale size
                prev_gen = generated_images[-1]
                target_shape = noise_pyramid[i].shape
                gen_input = jax.image.resize(
                    prev_gen, 
                    (target_shape[0], target_shape[1], target_shape[2], 3), 
                    method='bilinear'
                )
            
            # Generate at current scale
            gen_img = self.generators[i](gen_input, noise_pyramid[i], train)
            generated_images.append(gen_img)
            
        return generated_images

class DiscriminatorPyramid(nn.Module):
    """Multi-scale discriminator pyramid."""
    num_scales: int = 8
    channels: int = 32
    num_layers: int = 5
    
    def setup(self):
        self.discriminators = [
            Discriminator(
                channels=self.channels,
                num_layers=self.num_layers
            )
            for _ in range(self.num_scales)
        ]
        
    def __call__(self, images: List[jnp.ndarray], 
                 train: bool = True, 
                 scale: int = 0):
        """
        Discriminate images at a specific scale.
        
        Args:
            images: List of images (real or generated)
            train: Training mode flag  
            scale: Scale index to discriminate
            
        Returns:
            Discriminator output for the specified scale
        """
        return self.discriminators[scale](images[scale], train)

# Utility functions for model initialization and manipulation
def create_generator_pyramid(config):
    """Create generator pyramid with configuration."""
    return GeneratorPyramid(
        num_scales=config.num_scales,
        channels=config.generator_channels,
        num_layers=config.num_layers
    )

def create_discriminator_pyramid(config):
    """Create discriminator pyramid with configuration."""  
    return DiscriminatorPyramid(
        num_scales=config.num_scales,
        channels=config.discriminator_channels,
        num_layers=config.num_layers
    )

def initialize_model_parameters(model, key, input_shape):
    """Initialize model parameters with proper shapes."""
    dummy_input = jnp.ones(input_shape)
    return model.init(key, dummy_input)

def count_parameters(params):
    """Count total number of trainable parameters."""
    return sum(x.size for x in jax.tree_leaves(params))

def print_model_summary(generator_params, discriminator_params):
    """Print model architecture summary."""
    g_params = count_parameters(generator_params)
    d_params = count_parameters(discriminator_params)
    total_params = g_params + d_params
    
    print("=" * 50)
    print("MediSinGAN Model Summary")
    print("=" * 50)
    print(f"Generator parameters:     {g_params:,}")
    print(f"Discriminator parameters: {d_params:,}")
    print(f"Total parameters:         {total_params:,}")
    print("=" * 50)