import ml_collections
from typing import Dict, Any

def get_config() -> ml_collections.ConfigDict:
    """Get default configuration for MediSinGAN."""
    
    config = ml_collections.ConfigDict()
    
    # Dataset configuration
    config.dataset_name = "mhist"  # Options: mhist, brain_tumor, oasis
    config.input_image_size = 224
    config.data_dir = "./data"
    
    # Model architecture
    config.num_scales = 8
    config.scale_factor = 0.75
    config.min_size = 32
    config.max_size = 224
    config.generator_channels = 32
    config.discriminator_channels = 32
    config.num_layers = 5
    config.kernel_size = 3
    
    # Training parameters
    config.num_epochs = 2000
    config.batch_size = 1  # SinGAN trains on single images
    config.lr_g = 0.0005
    config.lr_d = 0.0005
    config.beta1 = 0.5
    config.beta2 = 0.999
    config.alpha = 10.0  # Reconstruction loss weight
    config.lambda_gp = 0.1  # Gradient penalty weight
    
    # JAX optimization
    config.use_jax = True
    config.jit_compile = True
    config.device = "gpu"  # Options: gpu, tpu, cpu
    config.precision = "float32"
    
    # Logging and monitoring
    config.use_wandb = True
    config.project_name = "medisingan"
    config.experiment_name = "default"
    config.log_every = 50
    config.save_every = 200
    config.sample_every = 100
    
    # Visualization
    config.save_intermediate_frames = True
    config.visualization_level = "advanced"  # Options: basic, advanced
    config.create_training_gif = True
    config.gif_duration = 0.5
    
    # Output directories
    config.output_dir = "./outputs"
    config.checkpoint_dir = "./checkpoints"
    config.samples_dir = "./samples"
    
    # System settings
    config.seed = 42
    config.num_workers = 4
    config.pin_memory = True
    
    # Medical-specific settings
    config.preserve_anatomy = True
    config.medical_validation = False
    config.augmentation_factor = 1
    config.enable_profiling = True
    config.profile_memory = True
    
    return config

def get_medical_dataset_config(dataset_name: str) -> Dict[str, Any]:
    """Get dataset-specific configurations."""
    
    configs = {
        "mhist": {
            "image_size": 224,
            "num_channels": 3,
            "normalization": "tanh",  # [-1, 1]
            "augmentation": True,
            "file_format": "png",
            "alpha": 10.0,
            "preserve_cellular_structure": True
        },
        "brain_tumor": {
            "image_size": 224,
            "num_channels": 3, 
            "normalization": "tanh",
            "augmentation": True,
            "file_format": "jpg",
            "alpha": 15.0,
            "preserve_anatomy": True
        },
        "oasis": {
            "image_size": 256,
            "num_channels": 1,  # Grayscale MRI
            "normalization": "tanh",
            "augmentation": False,  # Preserve medical accuracy
            "file_format": "nii",  # NIFTI format
            "alpha": 12.0,
            "cross_modality": True
        }
    }
    
    return configs.get(dataset_name, configs["mhist"])

def update_config_for_dataset(config: ml_collections.ConfigDict, dataset_name: str) -> ml_collections.ConfigDict:
    """Update base config with dataset-specific settings."""
    dataset_config = get_medical_dataset_config(dataset_name)
    
    for key, value in dataset_config.items():
        setattr(config, key, value)
    
    return config