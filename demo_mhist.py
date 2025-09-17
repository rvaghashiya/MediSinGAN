#!/usr/bin/env python3
"""
Demo script for MHIST histopathology dataset - MediSinGAN
Demonstrates medical image augmentation for histopathology samples
"""

import sys
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config.default_config import get_config, update_config_for_dataset
from medisingan.trainer import MediSinGANTrainer
from medisingan.data import MedicalImageDataset

def create_sample_histopathology_image():
    """Create a synthetic histopathology image for demo."""
    print("Creating sample histopathology image...")
    
    key = jax.random.PRNGKey(12345)
    size = 224
    
    # Base tissue structure
    img = jax.random.normal(key, (size, size, 3)) * 0.1
    
    # Create cellular pattern typical of histopathology
    x, y = jnp.meshgrid(jnp.linspace(0, 20, size), jnp.linspace(0, 20, size))
    
    # Cellular structures (nuclei pattern)
    nuclei_pattern = jnp.sin(x * 2) * jnp.cos(y * 2) * 0.4
    
    # Tissue fiber pattern
    fiber_pattern = jnp.sin(x * 8 + y * 4) * 0.2
    
    # Cytoplasm background
    cytoplasm = jnp.sin(x * 0.5) * jnp.cos(y * 0.5) * 0.3
    
    # Combine patterns for histopathology appearance
    img = img.at[:, :, 0].add(nuclei_pattern + cytoplasm)  # Nuclei (purple/blue)
    img = img.at[:, :, 1].add(fiber_pattern * 0.8)         # Tissue fibers (pink)
    img = img.at[:, :, 2].add(cytoplasm * 0.6)             # Background
    
    # Add some medical-realistic features
    center_x, center_y = size // 2, size // 2
    x_center, y_center = jnp.meshgrid(jnp.arange(size) - center_x, 
                                     jnp.arange(size) - center_y)
    
    # Glandular structure
    gland_mask = ((x_center**2 + y_center**2) < 1600) & ((x_center**2 + y_center**2) > 900)
    img = jnp.where(gland_mask[..., None], img + 0.3, img)
    
    # Normalize to [-1, 1] range
    img = jnp.clip(img, -1, 1)
    
    return img

def demo_mhist():
    """Run MHIST histopathology demo."""
    
    print("=" * 60)
    print("MediSinGAN MHIST Histopathology Demo")
    print("=" * 60)
    print()
    print("This demo demonstrates:")
    print("• Single-image learning on histopathology data")
    print("• Multi-scale generation (32x32 → 224x224)")
    print("• Preservation of cellular structures")
    print("• JAX-optimized training pipeline")
    print("• Weights & Biases experiment tracking")
    print()
    
    # Get and configure settings
    config = get_config()
    config = update_config_for_dataset(config, "mhist")
    
    # MHIST-specific configuration
    config.dataset_name = "mhist"
    config.input_image_size = 224
    config.num_scales = 6  # Reduced for demo
    config.num_epochs = 500  # Reduced for demo
    config.alpha = 10.0  # Standard reconstruction weight for histopathology
    config.preserve_cellular_structure = True
    
    # Demo-specific settings
    config.experiment_name = "mhist_histopathology_demo"
    config.project_name = "medisingan_demos"
    config.output_dir = "./outputs/mhist_demo"
    config.log_every = 25
    config.sample_every = 50
    config.save_intermediate_frames = True
    config.visualization_level = "advanced"
    
    print(f"Configuration:")
    print(f"  Dataset: {config.dataset_name}")
    print(f"  Image size: {config.input_image_size}x{config.input_image_size}")
    print(f"  Scales: {config.num_scales}")
    print(f"  Epochs per scale: {config.num_epochs}")
    print(f"  Reconstruction weight (alpha): {config.alpha}")
    print(f"  Output directory: {config.output_dir}")
    print()
    
    # Create or load input image
    input_image_path = Path("examples/sample_histopathology.png")
    
    if input_image_path.exists():
        print(f"Loading input image: {input_image_path}")
        try:
            from PIL import Image
            pil_image = Image.open(input_image_path).convert('RGB')
            pil_image = pil_image.resize((config.input_image_size, config.input_image_size))
            real_image = jnp.array(pil_image) / 255.0 * 2 - 1
            print(f"Successfully loaded image: {real_image.shape}")
        except Exception as e:
            print(f" Error loading image: {e}")
            print("Creating synthetic histopathology image...")
            real_image = create_sample_histopathology_image()
    else:
        print(f"Sample image not found at {input_image_path}")
        print("Creating synthetic histopathology image for demo...")
        real_image = create_sample_histopathology_image()
        
        # Save the synthetic image for future use
        input_image_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from PIL import Image
            img_uint8 = ((real_image + 1) * 127.5).astype(jnp.uint8)
            pil_image = Image.fromarray(np.array(img_uint8))
            pil_image.save(input_image_path)
            print(f"Saved synthetic image to: {input_image_path}")
        except Exception as e:
            print(f" Could not save image: {e}")
    
    print(f"Input image statistics:")
    print(f"  Shape: {real_image.shape}")
    print(f"  Range: [{jnp.min(real_image):.3f}, {jnp.max(real_image):.3f}]")
    print(f"  Mean: {jnp.mean(real_image):.3f}")
    print()
    
    # Initialize trainer
    print("Initializing MediSinGAN trainer...")
    trainer = MediSinGANTrainer(config)
    
    # Start training
    print("Starting histopathology training...")
    # print("Expected benefits:")
    # print("  • Generate diverse polyp tissue samples")
    # print("  • Preserve cellular morphology")
    # print("  • Augment rare pathology cases")
    # print("  • Improve classification model robustness")
    print()
    
    start_time = time.time()
    
    try:
        # Train the model
        results = trainer.train(real_image)
        
        training_time = time.time() - start_time
        
        print("Training completed successfully!")
        print(f" Total training time: {training_time/60:.1f} minutes")
        
        # Generate final samples
        print("\nGenerating final histopathology samples...")
        final_samples = trainer.generate_final_samples(real_image, num_samples=8)
        
        # Save results
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save final samples
        for i, sample in enumerate(final_samples):
            sample_img = ((sample + 1) * 127.5).astype(jnp.uint8)
            sample_pil = Image.fromarray(np.array(sample_img))
            sample_path = output_dir / f"generated_histopathology_{i:02d}.png"
            sample_pil.save(sample_path)
        
        print(f"Saved {len(final_samples)} generated samples to: {output_dir}")
        
        # Print timing summary
        if 'final_timing_stats' in results:
            print("\n Performance Summary:")
            timing_stats = results['final_timing_stats']
            if 'individual_stats' in timing_stats:
                for component, stats in timing_stats['individual_stats'].items():
                    total_time = stats.get('total_time', stats.get('total', 0))
                    print(f"    {component:20s}: {total_time:6.2f}s")
            
            total_time = timing_stats.get('total_time', training_time)
            print(f"    {'Total Time':20s}: {total_time:6.2f}s ({total_time/60:.1f} min)")
        
        # Medical impact summary
        # print("\n Medical Impact:")
        # print("  ✓ Generated diverse histopathology samples")
        # print("  ✓ Preserved cellular and tissue architecture")
        # print("  ✓ Created data for polyp classification improvement")
        # print("  ✓ Demonstrated single-image medical augmentation")
        
        if config.use_wandb:
            print(f"\nView detailed results at: {wandb.run.url}")
        
        print(f"\nMHIST histopathology demo completed!")
        print(f"Results saved to: {output_dir}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n Demo interrupted by user")
        return 1
        
    except Exception as e:
        print(f"\nDemo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    import time
    exit(demo_mhist())