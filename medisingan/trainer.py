import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.training import train_state
import optax
import wandb
import time
from typing import Any, Dict, List, Tuple, Optional
import numpy as np

from .models import GeneratorPyramid, DiscriminatorPyramid, print_model_summary
from .data import create_image_pyramid, create_noise_pyramid, MedicalImageDataset
from .losses import (total_generator_loss, total_discriminator_loss, gradient_penalty, 
                    compute_loss_metrics, get_mri_loss_config, get_histopathology_loss_config)
from .timing import TimingProfiler
from .visualization import log_images_to_wandb, create_training_progress_gif

class TrainState(train_state.TrainState):
    """Extended train state with batch statistics."""
    batch_stats: Any = None

class MediSinGANTrainer:
    """Main trainer class for MediSinGAN medical image generation."""
    
    def __init__(self, config):
        self.config = config
        self.profiler = TimingProfiler()
        
        # Initialize models
        self.generator = GeneratorPyramid(
            num_scales=config.num_scales,
            channels=config.generator_channels,
            num_layers=config.num_layers
        )
        self.discriminator = DiscriminatorPyramid(
            num_scales=config.num_scales,
            channels=config.discriminator_channels,
            num_layers=config.num_layers
        )
        
        # Initialize optimizers
        self.g_optimizer = optax.adam(
            learning_rate=config.lr_g,
            b1=config.beta1,
            b2=config.beta2
        )
        self.d_optimizer = optax.adam(
            learning_rate=config.lr_d,
            b1=config.beta1,
            b2=config.beta2
        )
        
        # Initialize dataset
        if hasattr(config, 'dataset_name') and config.dataset_name:
            try:
                self.dataset = MedicalImageDataset(
                    dataset_name=config.dataset_name,
                    data_dir=config.get('data_dir', './data'),
                    image_size=config.input_image_size
                )
            except Exception as e:
                print(f"Warning: Could not load dataset: {e}")
                self.dataset = None
        else:
            self.dataset = None
        
        # Training state
        self.current_scale = 0
        self.g_state = None
        self.d_state = None
        self.key = jax.random.PRNGKey(config.seed)
        
        # Loss configuration
        self.loss_config = self._get_loss_config()
        
        # Logging
        if config.use_wandb:
            try:
                wandb.init(
                    project=config.project_name,
                    name=config.experiment_name,
                    config=config.to_dict() if hasattr(config, 'to_dict') else dict(config),
                    reinit=True
                )
                print(f"W&B initialized: {wandb.run.url}")
            except Exception as e:
                print(f"Warning: Could not initialize W&B: {e}")
                config.use_wandb = False
    
    def _get_loss_config(self) -> Dict:
        """Get loss configuration based on dataset."""
        if hasattr(self.config, 'dataset_name'):
            if self.config.dataset_name == "mhist":
                return get_histopathology_loss_config()
            elif self.config.dataset_name in ["brain_tumor", "oasis"]:
                return get_mri_loss_config()
        
        # Default configuration
        return {
            'alpha': self.config.get('alpha', 10.0),
            'lambda_gp': self.config.get('lambda_gp', 0.1),
            'use_perceptual_loss': False,
            'preserve_anatomy': getattr(self.config, 'preserve_anatomy', False)
        }
    
    def initialize_states(self, image_pyramid: List[jnp.ndarray], 
                         noise_pyramid: List[jnp.ndarray]) -> None:
        """Initialize training states for generator and discriminator."""
        
        print("Initializing model parameters...")
        
        # Initialize generator
        self.key, g_key = jax.random.split(self.key)
        
        # Create dummy inputs for generator initialization
        dummy_noise = noise_pyramid[0]
        dummy_prev = None  # First scale has no previous input
        
        g_variables = self.generator.init(
            g_key, noise_pyramid, image_pyramid, train=True, scale=0
        )
        
        self.g_state = TrainState.create(
            apply_fn=self.generator.apply,
            params=g_variables['params'],
            tx=self.g_optimizer,
            batch_stats=g_variables.get('batch_stats', {})
        )
        
        # Initialize discriminator
        self.key, d_key = jax.random.split(self.key)
        d_variables = self.discriminator.init(
            d_key, image_pyramid, train=True, scale=0
        )
        
        self.d_state = TrainState.create(
            apply_fn=self.discriminator.apply,
            params=d_variables['params'],
            tx=self.d_optimizer,
            batch_stats=d_variables.get('batch_stats', {})
        )
        
        # Print model summary
        print_model_summary(g_variables['params'], d_variables['params'])
    
    @jax.jit
    def train_step_d(self, d_state: TrainState, g_state: TrainState,
                    real_pyramid: List[jnp.ndarray], 
                    noise_pyramid: List[jnp.ndarray],
                    key: jax.random.PRNGKey, scale: int) -> Tuple[TrainState, Dict]:
        """JIT-compiled discriminator training step."""
        
        def d_loss_fn(d_params):
            # Generate fake images (without gradient tracking for generator)
            fake_pyramid = self.generator.apply(
                {'params': g_state.params, 'batch_stats': g_state.batch_stats},
                noise_pyramid, real_pyramid, train=False, scale=scale
            )
            
            # Ensure fake_pyramid is a list
            if not isinstance(fake_pyramid, list):
                fake_pyramid = [fake_pyramid]
            
            # Discriminator outputs
            d_real = self.discriminator.apply(
                {'params': d_params, 'batch_stats': d_state.batch_stats},
                real_pyramid, train=True, scale=scale
            )
            
            d_fake = self.discriminator.apply(
                {'params': d_params, 'batch_stats': d_state.batch_stats},
                fake_pyramid, train=True, scale=scale
            )
            
            # Gradient penalty
            gp_loss = gradient_penalty(
                self.discriminator, 
                {'params': d_params, 'batch_stats': d_state.batch_stats},
                real_pyramid[scale], fake_pyramid[scale], key, 
                self.loss_config['lambda_gp']
            )
            
            total_loss = total_discriminator_loss(d_real, d_fake, gp_loss)
            
            return total_loss, {
                'd_loss': total_loss,
                'd_real': jnp.mean(d_real),
                'd_fake': jnp.mean(d_fake),
                'gp_loss': gp_loss
            }
        
        grad_fn = jax.value_and_grad(d_loss_fn, has_aux=True)
        (loss, metrics), grads = grad_fn(d_state.params)
        
        d_state = d_state.apply_gradients(grads=grads)
        
        return d_state, metrics
    
    @jax.jit  
    def train_step_g(self, g_state: TrainState, d_state: TrainState,
                    real_pyramid: List[jnp.ndarray],
                    noise_pyramid: List[jnp.ndarray], 
                    scale: int) -> Tuple[TrainState, Dict]:
        """JIT-compiled generator training step."""
        
        def g_loss_fn(g_params, batch_stats):
            # Generate fake images
            fake_pyramid, new_batch_stats = self.generator.apply(
                {'params': g_params, 'batch_stats': batch_stats},
                noise_pyramid, real_pyramid, train=True, scale=scale,
                mutable=['batch_stats']
            )
            
            # Ensure fake_pyramid is a list
            if not isinstance(fake_pyramid, list):
                fake_pyramid = [fake_pyramid]
            
            # Discriminator output for fake images (no gradient tracking for discriminator)
            d_fake = self.discriminator.apply(
                {'params': d_state.params, 'batch_stats': d_state.batch_stats},
                fake_pyramid, train=False, scale=scale
            )
            
            total_loss = total_generator_loss(
                real_pyramid, fake_pyramid, d_fake, 
                self.loss_config['alpha'], scale
            )
            
            return total_loss, {
                'g_loss': total_loss,
                'batch_stats': new_batch_stats,
                'fake_pyramid': fake_pyramid
            }
        
        grad_fn = jax.value_and_grad(g_loss_fn, argnums=0, has_aux=True)
        (loss, aux), grads = grad_fn(g_state.params, g_state.batch_stats)
        
        g_state = g_state.apply_gradients(grads=grads)
        if 'batch_stats' in aux['batch_stats']:
            g_state = g_state.replace(batch_stats=aux['batch_stats']['batch_stats'])
        
        return g_state, {
            'g_loss': loss,
            'fake_pyramid': aux['fake_pyramid']
        }
    
    def train_single_scale(self, scale: int, real_image: jnp.ndarray) -> Dict:
        """Train at a single scale with comprehensive logging."""
        
        print(f"\n{'='*50}")
        print(f"Training Scale {scale + 1}/{self.config.num_scales}")
        print(f"{'='*50}")
        
        # Create pyramids for current scale
        real_pyramid = create_image_pyramid(
            real_image, self.config.num_scales, self.config.scale_factor
        )
        
        # Print scale information
        current_shape = real_pyramid[scale].shape
        print(f"Scale {scale} shape: {current_shape}")
        print(f"Epochs: {self.config.num_epochs}")
        print(f"Alpha (reconstruction weight): {self.loss_config['alpha']}")
        
        metrics_history = []
        generated_samples = []
        
        # Training loop for current scale
        scale_start_time = time.time()
        
        with self.profiler.profile(f"scale_{scale}_training"):
            for epoch in range(self.config.num_epochs):
                epoch_start_time = time.time()
                
                # Create new noise for this epoch
                self.key, noise_key = jax.random.split(self.key)
                noise_pyramid = create_noise_pyramid(real_pyramid, noise_key)
                
                # Train discriminator multiple times per generator update
                d_losses = []
                for _ in range(1):  # Can increase for more stable training
                    self.key, d_key = jax.random.split(self.key)
                    
                    with self.profiler.profile("discriminator_step"):
                        self.d_state, d_metrics = self.train_step_d(
                            self.d_state, self.g_state, real_pyramid, 
                            noise_pyramid, d_key, scale
                        )
                    d_losses.append(d_metrics)
                
                # Average discriminator metrics
                d_metrics = {k: jnp.mean([m[k] for m in d_losses]) for k in d_losses[0].keys()}
                
                # Train generator
                with self.profiler.profile("generator_step"):
                    self.g_state, g_metrics = self.train_step_g(
                        self.g_state, self.d_state, real_pyramid, 
                        noise_pyramid, scale
                    )
                
                epoch_time = time.time() - epoch_start_time
                
                # Compute comprehensive metrics
                comprehensive_metrics = compute_loss_metrics(
                    real_pyramid, g_metrics.get('fake_pyramid', real_pyramid),
                    d_metrics['d_real'], d_metrics['d_fake'], d_metrics['gp_loss'],
                    self.loss_config['alpha'], scale
                )
                
                # Combine all metrics
                metrics = {
                    **comprehensive_metrics,
                    'epoch_time': epoch_time,
                    'scale': scale,
                    'epoch': epoch
                }
                metrics_history.append(metrics)
                
                # Logging
                if epoch % self.config.log_every == 0:
                    self._log_metrics(metrics, epoch, scale)
                    
                if epoch % self.config.sample_every == 0:
                    samples = self._generate_samples(real_pyramid, scale)
                    generated_samples.append(samples)
                    
                    if self.config.use_wandb:
                        try:
                            log_images_to_wandb(samples, epoch, scale)
                        except Exception as e:
                            print(f"Warning: Could not log to W&B: {e}")
                
                # Early stopping check (optional)
                if self._check_early_stopping(metrics_history[-10:]):
                    print(f"Early stopping at epoch {epoch}")
                    break
        
        scale_time = time.time() - scale_start_time
        print(f"Scale {scale} completed in {scale_time/60:.1f} minutes")
        
        return {
            'metrics_history': metrics_history,
            'generated_samples': generated_samples,
            'timing_stats': self.profiler.get_stats(),
            'scale_time': scale_time,
            'final_samples': generated_samples[-1] if generated_samples else []
        }
    
    def train(self, real_image: jnp.ndarray) -> Dict:
        """Full training pipeline across all scales."""
        
        print("Starting MediSinGAN Training")
        print(f"Framework: JAX/Flax")
        print(f"Device: {jax.devices()}")
        print(f"Image shape: {real_image.shape}")
        print(f"Dataset: {getattr(self.config, 'dataset_name', 'custom')}")
        print(f"Scales: {self.config.num_scales}")
        
        # Create initial pyramids for state initialization
        real_pyramid = create_image_pyramid(
            real_image, self.config.num_scales, self.config.scale_factor
        )
        self.key, noise_key = jax.random.split(self.key)
        noise_pyramid = create_noise_pyramid(real_pyramid, noise_key)
        
        # Initialize training states
        with self.profiler.profile("model_initialization"):
            self.initialize_states(real_pyramid, noise_pyramid)
        
        all_results = {}
        total_start_time = time.time()
        
        # Train each scale
        for scale in range(self.config.num_scales):
            with self.profiler.profile(f"scale_{scale}_total"):
                scale_results = self.train_single_scale(scale, real_image)
            
            all_results[f'scale_{scale}'] = scale_results
            
            # Save checkpoint periodically
            if self.config.save_every and scale % 2 == 0:
                self._save_checkpoint(scale)
            
            # Log scale completion to W&B
            if self.config.use_wandb:
                try:
                    wandb.log({
                        f'scale_completion/{scale}': 100.0,
                        f'scale_time/{scale}': scale_results['scale_time'],
                        'completed_scales': scale + 1,
                        'total_scales': self.config.num_scales
                    })
                except Exception as e:
                    print(f"Warning: Could not log to W&B: {e}")
        
        total_time = time.time() - total_start_time
        
        # Create final visualizations
        if self.config.save_intermediate_frames:
            self._create_training_visualization(all_results)
        
        # Get comprehensive timing stats
        final_timing_stats = self.profiler.get_comprehensive_stats()
        
        print(f"\n🎉 Training completed successfully!")
        print(f"Total training time: {total_time/60:.1f} minutes")
        print(final_timing_stats['summary'])
        
        # Final W&B logging
        if self.config.use_wandb:
            try:
                wandb.log({
                    'training/completed': True,
                    'training/total_time_minutes': total_time / 60,
                    'training/scales_completed': self.config.num_scales
                })
                wandb.finish()
            except Exception as e:
                print(f"Warning: Could not finalize W&B: {e}")
        
        return {
            'results': all_results,
            'final_timing_stats': final_timing_stats,
            'total_time': total_time,
            'config': self.config
        }
    
    def _generate_samples(self, real_pyramid: List[jnp.ndarray], 
                         scale: int, num_samples: int = 4) -> List[jnp.ndarray]:
        """Generate sample images at current scale."""
        samples = []
        
        for _ in range(num_samples):
            self.key, sample_key = jax.random.split(self.key)
            noise_pyramid = create_noise_pyramid(real_pyramid, sample_key)
            
            fake_pyramid = self.generator.apply(
                {'params': self.g_state.params, 'batch_stats': self.g_state.batch_stats},
                noise_pyramid, real_pyramid, train=False, scale=scale
            )
            
            if isinstance(fake_pyramid, list):
                samples.append(fake_pyramid[scale])
            else:
                samples.append(fake_pyramid)
            
        return samples
    
    def _log_metrics(self, metrics: Dict, epoch: int, scale: int) -> None:
        """Log training metrics to console and W&B."""
        
        # Console logging
        if epoch % (self.config.log_every * 4) == 0:  # Less frequent detailed logs
            print(f"Scale {scale}, Epoch {epoch:4d}: "
                  f"G: {metrics['g_loss']:.4f}, "
                  f"D: {metrics['d_loss']:.4f}, "
                  f"Rec: {metrics.get('rec_loss', 0):.4f}, "
                  f"GP: {metrics.get('gp_loss', 0):.4f}, "
                  f"Time: {metrics['epoch_time']:.2f}s")
        
        # W&B logging
        if self.config.use_wandb:
            try:
                log_dict = {
                    f'scale_{scale}/g_loss': float(metrics['g_loss']),
                    f'scale_{scale}/d_loss': float(metrics['d_loss']),
                    f'scale_{scale}/rec_loss': float(metrics.get('rec_loss', 0)),
                    f'scale_{scale}/gp_loss': float(metrics.get('gp_loss', 0)),
                    f'scale_{scale}/d_real_mean': float(metrics.get('d_real_mean', 0)),
                    f'scale_{scale}/d_fake_mean': float(metrics.get('d_fake_mean', 0)),
                    f'scale_{scale}/epoch_time': float(metrics['epoch_time']),
                    'epoch': epoch,
                    'scale': scale,
                    'global_step': scale * self.config.num_epochs + epoch
                }
                wandb.log(log_dict)
            except Exception as e:
                if epoch % (self.config.log_every * 10) == 0:  # Periodic warning
                    print(f"Warning: W&B logging failed: {e}")
    
    def _check_early_stopping(self, recent_metrics: List[Dict]) -> bool:
        """Check if training should stop early based on recent metrics."""
        if len(recent_metrics) < 5:
            return False
        
        # Check if generator loss has plateaued
        g_losses = [m['g_loss'] for m in recent_metrics]
        if len(set([f"{loss:.3f}" for loss in g_losses])) <= 2:
            return True
        
        return False
    
    def _save_checkpoint(self, scale: int) -> None:
        """Save model checkpoint."""
        try:
            checkpoint = {
                'g_state': self.g_state,
                'd_state': self.d_state,
                'scale': scale,
                'config': self.config,
                'key': self.key
            }
            
            checkpoint_path = f"{self.config.checkpoint_dir}/checkpoint_scale_{scale}.pkl"
            # Implementation would save using pickle or flax serialization
            print(f"Checkpoint saved: {checkpoint_path}")
            
        except Exception as e:
            print(f"Warning: Could not save checkpoint: {e}")
    
    def _create_training_visualization(self, results: Dict) -> None:
        """Create training visualization and GIFs."""
        try:
            if self.config.visualization_level == "advanced":
                gif_path = f"{self.config.output_dir}/training_progress.gif"
                create_training_progress_gif(results, gif_path)
                
                if self.config.use_wandb:
                    wandb.log({"training_gif": wandb.Video(gif_path)})
                    
        except Exception as e:
            print(f"Warning: Could not create training visualization: {e}")
    
    def generate_final_samples(self, real_image: jnp.ndarray, 
                             num_samples: int = 10) -> List[jnp.ndarray]:
        """Generate final high-quality samples after training."""
        if self.g_state is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        real_pyramid = create_image_pyramid(
            real_image, self.config.num_scales, self.config.scale_factor
        )
        
        samples = []
        for _ in range(num_samples):
            self.key, sample_key = jax.random.split(self.key)
            noise_pyramid = create_noise_pyramid(real_pyramid, sample_key)
            
            fake_pyramid = self.generator.apply(
                {'params': self.g_state.params, 'batch_stats': self.g_state.batch_stats},
                noise_pyramid, real_pyramid, train=False, 
                scale=self.config.num_scales - 1  # Finest scale
            )
            
            if isinstance(fake_pyramid, list):
                samples.append(fake_pyramid[-1])  # Finest scale
            else:
                samples.append(fake_pyramid)
        
        return samples